from official import *  # noqa  (in the notebook these names already exist)
# ===== NOTEBOOK CELL START =====
# OUR MODIFIED TRAINING CODE — step-by-step extensions of the supplied train_candidate() / train_mlp().
# Called with default arguments, both functions reproduce the supplied baselines exactly.
# Every preprocessing step and model is fitted on Train rows only. Validation is used only for selection
# (threshold, checkpoint, settings); Validation rows never enter a gradient/tree update. Test is untouched.
# Candidates keep the supplied dict format, so the supplied predict_candidate() and Test cell work unchanged.
import functools
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, QuantileTransformer, FunctionTransformer
from sklearn.impute import KNNImputer

GRID_PROVIDED = np.linspace(0.01, 0.99, 99)            # the supplied THRESHOLDS grid
GRID_FINE = np.round(np.arange(0.001, 1.0, 0.001), 3)  # step 0.001


def fast_threshold(y_true, prob, grid=GRID_PROVIDED):
    """Same rule as the supplied select_threshold(): highest Macro-F1; ties -> closest to 0.5, then smaller."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    pred = prob[None, :] >= grid[:, None]
    pos = y_true == 1
    tp = (pred & pos).sum(1); fp = (pred & ~pos).sum(1)
    fn = pos.sum() - tp; tn = (~pos).sum() - fp
    macro = np.round((2 * tp / np.maximum(2 * tp + fp + fn, 1) + 2 * tn / np.maximum(2 * tn + fp + fn, 1)) / 2, 12)
    i = np.lexsort((grid, np.abs(grid - 0.5), -macro))[0]
    return float(grid[i]), float(macro[i])


def _pre_scaler(name):
    return {"standard": StandardScaler(), "robust": RobustScaler(quantile_range=(5, 95)),
            "quantile": QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=0)}[name]


@functools.lru_cache(maxsize=32)
def fit_preprocessor_v2(mode="native", miss_thr=1.0, pre_scale=None):
    """Supplied fit_preprocessor() on Train + (a) drop columns whose Train missing rate > miss_thr,
    (b) optional NaN-aware scaling before imputation, (c) KNN imputation ('knn5')."""
    if miss_thr >= 1.0 and pre_scale is None and mode in {"native", "mean", "median"}:
        return fit_preprocessor(X_train, mode)                      # exactly the supplied helper
    columns = X_train.columns[X_train.nunique(dropna=True) > 1]
    columns = columns[X_train[columns].isna().mean().to_numpy() <= miss_thr].tolist()
    steps = [("scale", _pre_scaler(pre_scale))] if pre_scale else []
    if mode in {"mean", "median"}:
        steps.append(("impute", SimpleImputer(strategy=mode)))
    elif mode.startswith("knn"):
        if not pre_scale:
            steps.append(("scale", StandardScaler()))               # distances need comparable scales
        steps.append(("impute", KNNImputer(n_neighbors=int(mode[3:]))))
    else:
        assert mode == "native", mode
    imputer = Pipeline(steps).fit(X_train[columns]) if steps else None
    return {"mode": mode, "columns": columns, "imputer": imputer}


def _prep_info(mode, miss_thr, pre_scale, **extra):
    return {"prep_mode": mode, "miss_thr": miss_thr, "pre_scale": pre_scale, **extra}


def train_candidate_v2(mode="native", overrides=None, miss_thr=1.0, pre_scale=None, seed=TRAIN_SEED):
    """Supplied train_candidate() + column filter / imputation options + training seed."""
    preprocessing = fit_preprocessor_v2(mode, miss_thr, pre_scale)
    params = {**BASE_PARAMS, "random_state": seed, **(overrides or {})}
    model = XGBClassifier(**params)
    model.fit(transform_features(X_train, preprocessing), y_train)
    val_prob = model.predict_proba(transform_features(X_val, preprocessing))[:, 1]
    return {"model": model, "preprocessing": preprocessing, "params": {**params, **_prep_info(mode, miss_thr, pre_scale)},
            "mode": mode, "val_prob": val_prob, "family": "XGBoost"}


def make_mlp_v2(input_dim, params):
    """Supplied make_mlp() + optional BatchNorm after each hidden Linear."""
    layers = []
    for width in params["hidden_sizes"]:
        layers.append(nn.Linear(input_dim, width))
        if params.get("norm") == "bn":
            layers.append(nn.BatchNorm1d(width))
        layers += [nn.ReLU(), nn.Dropout(params["dropout"])]
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, 1))


MLP_V2_EXTRA = dict(ckpt="val@0.5", os_ratio=0.0, os_noise=0.0, input_noise=0.0, norm=None, sched=None, clip=0)


def train_mlp_v2(mode="median", overrides=None, miss_thr=1.0, pre_scale=None, grid=GRID_PROVIDED):
    """Supplied train_mlp() + options (defaults = supplied behaviour):
    ckpt: 'val@0.5' (supplied) | 'val_tuned' (Validation Macro-F1 at the Validation-tuned threshold) | 'last'
    os_ratio/os_noise: per epoch, resample Train fails until fail:pass = os_ratio, adding Gaussian noise (std os_noise)
                       to the copies ("virtual" fail samples; Train only)
    input_noise: Gaussian noise on every Train mini-batch; norm: 'bn'; sched: 'cos' (cosine LR decay); clip: |z| <= clip
    """
    params = {**MLP_BASE_PARAMS, **MLP_V2_EXTRA, **(overrides or {})}
    torch.manual_seed(params["seed"])
    torch.set_num_threads(2)
    preprocessing = dict(fit_preprocessor_v2(mode, miss_thr, pre_scale))
    assert mode != "native", "MLP requires finite inputs; impute first."
    train_array = transform_features(X_train, preprocessing)
    val_array = transform_features(X_val, preprocessing)
    scaler = StandardScaler().fit(train_array)
    if params["clip"]:
        c = params["clip"]
        scaler = Pipeline([("std", scaler), ("clip", FunctionTransformer(np.clip, kw_args={"a_min": -c, "a_max": c}))])
    preprocessing["scaler"] = scaler
    tx = torch.tensor(scaler.transform(train_array), dtype=torch.float32)
    vx = torch.tensor(scaler.transform(val_array), dtype=torch.float32)
    ty = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    assert torch.isfinite(tx).all() and torch.isfinite(vx).all()
    gen = torch.Generator().manual_seed(params["seed"])
    loader = DataLoader(TensorDataset(tx, ty), batch_size=params["batch_size"], shuffle=True, generator=gen)
    pos_rows = torch.nonzero(ty == 1).squeeze(1)
    n_extra = max(0, int(params["os_ratio"] * int((ty == 0).sum())) - len(pos_rows))
    model = make_mlp_v2(tx.shape[1], params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=params["epochs"])
                 if params["sched"] == "cos" else None)
    history, best_score, best_state, best_epoch = [], -1.0, None, None
    for epoch in range(params["epochs"]):
        model.train()
        if n_extra:  # fresh noisy copies of Train fails every epoch
            pick = pos_rows[torch.randint(len(pos_rows), (n_extra,), generator=gen)]
            ex = tx[pick] + params["os_noise"] * torch.randn(n_extra, tx.shape[1], generator=gen)
            loader = DataLoader(TensorDataset(torch.cat([tx, ex]), torch.cat([ty, ty[pick]])),
                                batch_size=params["batch_size"], shuffle=True, generator=gen)
        total_loss, n_seen = 0.0, 0
        for xb, yb in loader:
            if params["input_noise"] > 0:
                xb = xb + params["input_noise"] * torch.randn(xb.shape, generator=gen)
            optimizer.zero_grad()
            loss = mlp_loss(model(xb).squeeze(1), yb, params)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb); n_seen += len(yb)
        if scheduler is not None:
            scheduler.step()
        model.eval()
        with torch.no_grad():
            val_prob = torch.sigmoid(model(vx).squeeze(1)).numpy()
        if params["ckpt"] == "val_tuned":
            score = fast_threshold(y_val, val_prob, grid)[1]
        else:
            score = evaluate_scores(y_val, val_prob)[MAIN_METRIC]
        history.append({"Epoch": epoch + 1, "Train loss": total_loss / n_seen, "Validation score": score})
        if params["ckpt"] == "last" or score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(vx).squeeze(1)).numpy()
    return {"model": model, "preprocessing": preprocessing,
            "params": {**params, **_prep_info(mode, miss_thr, pre_scale)},
            "mode": mode, "family": "MLP", "val_prob": val_prob,
            "history": history, "best_epoch": best_epoch}


def run_config(family, cfg, seed=TRAIN_SEED, grid=GRID_PROVIDED):
    """cfg = {'mode', 'miss_thr', 'pre_scale', 'params': overrides}. Returns (candidate, Validation summary)."""
    kw = dict(mode=cfg.get("mode", "native" if family == "XGBoost" else "median"),
              miss_thr=cfg.get("miss_thr", 1.0), pre_scale=cfg.get("pre_scale"))
    p = dict(cfg.get("params", {}))
    if family == "XGBoost":
        cand = train_candidate_v2(overrides=p, seed=seed, **kw)
    else:
        cand = train_mlp_v2(overrides={**p, "seed": seed}, grid=grid, **kw)
    thr, f1 = fast_threshold(y_val, cand["val_prob"], grid)
    return cand, {"seed": seed, "threshold": thr, "f1_tuned": f1,
                  "f1_at_0.5": evaluate_scores(y_val, cand["val_prob"], 0.5)[MAIN_METRIC],
                  "ap": average_precision_score(y_val, cand["val_prob"]), "best_epoch": cand.get("best_epoch")}
