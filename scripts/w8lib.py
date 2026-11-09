from official import *  # noqa  (in the notebook these names already exist)
# ===== NOTEBOOK CELL START =====
# OUR EXPERIMENT CODE — fits every preprocessing step and model on Train rows only;
# Validation is used only to pick settings / checkpoint / threshold; Test is not touched.
# Candidates use the same dict format as the supplied helpers, so predict_candidate() works unchanged.
import functools
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, QuantileTransformer, FunctionTransformer
from sklearn.impute import KNNImputer

THRESHOLD_GRID = np.round(np.arange(0.001, 1.0, 0.001), 3)  # finer than the default 0.01 grid


def fast_threshold(y_true, prob, grid=THRESHOLD_GRID):
    """Vectorised select_threshold(): highest Validation Macro-F1; ties -> closest to 0.5, then smaller."""
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    pred = prob[None, :] >= grid[:, None]
    pos = y_true == 1
    tp = (pred & pos).sum(1); fp = (pred & ~pos).sum(1)
    fn = pos.sum() - tp; tn = (~pos).sum() - fp
    f1_fail = 2 * tp / np.maximum(2 * tp + fp + fn, 1)
    f1_pass = 2 * tn / np.maximum(2 * tn + fp + fn, 1)
    macro = np.round((f1_fail + f1_pass) / 2, 12)
    i = np.lexsort((grid, np.abs(grid - 0.5), -macro))[0]
    return float(grid[i]), float(macro[i])


def usable_columns(miss_thr):
    """Train-only column filter: non-constant (as fit_preprocessor) and Train missing rate <= miss_thr."""
    cols = X_train.columns[X_train.nunique(dropna=True) > 1]
    return cols[X_train[cols].isna().mean().to_numpy() <= miss_thr].tolist()


def _scaler(name):
    return {"standard": StandardScaler(), "robust": RobustScaler(quantile_range=(5, 95)),
            "quantile": QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=0)}[name]


@functools.lru_cache(maxsize=64)
def _prep_cached(miss_thr, scale, impute, clip, indicator):
    columns = usable_columns(miss_thr)
    steps = []
    if scale != "none":
        steps.append(("scale", _scaler(scale)))          # NaN-aware, fit on Train
    if impute in ("mean", "median"):
        steps.append(("impute", SimpleImputer(strategy=impute, add_indicator=indicator)))
    elif impute.startswith("knn"):
        steps.append(("impute", KNNImputer(n_neighbors=int(impute[3:]), add_indicator=indicator)))
    else:
        assert impute == "native", impute                  # XGBoost only: keep NaN
    if clip:
        steps.append(("clip", FunctionTransformer(np.clip, kw_args={"a_min": -clip, "a_max": clip})))
    pipe = Pipeline(steps).fit(X_train[columns]) if steps else None
    pre = {"mode": impute, "columns": columns, "imputer": pipe}
    return pre, transform_features(X_train, pre), transform_features(X_val, pre)


def make_preprocessing(p):
    return _prep_cached(p.get("miss_thr", 1.0), p.get("scale", "none"), p.get("impute", "native"),
                        p.get("clip", 0), p.get("indicator", False))


XGB_KEYS = ["n_estimators", "learning_rate", "max_depth", "min_child_weight", "subsample", "colsample_bytree",
            "colsample_bynode", "gamma", "reg_lambda", "reg_alpha", "scale_pos_weight", "max_delta_step"]


def train_xgb(p, seed=TRAIN_SEED):
    """One XGBClassifier fitted on Train; native NaN handling unless an imputer is chosen."""
    pre, Ztr, Zva = make_preprocessing(p)
    model = XGBClassifier(objective="binary:logistic", tree_method="hist", eval_metric="logloss",
                          random_state=seed, n_jobs=1, **{k: p[k] for k in XGB_KEYS if k in p})
    model.fit(Ztr, y_train)
    return {"model": model, "preprocessing": pre, "params": {**p, "seed": seed}, "mode": pre["mode"],
            "val_prob": model.predict_proba(Zva)[:, 1], "family": "XGBoost"}


def build_mlp(d, p):
    act = {"relu": nn.ReLU, "gelu": nn.GELU, "silu": nn.SiLU}[p.get("act", "relu")]
    layers = [nn.Dropout(p["in_drop"])] if p.get("in_drop", 0) > 0 else []
    for i in range(p.get("n_layers", 2)):
        h = max(8, int(p.get("width", 128) * p.get("taper", 1.0) ** i))
        layers.append(nn.Linear(d, h))
        if p.get("norm") == "bn": layers.append(nn.BatchNorm1d(h))
        elif p.get("norm") == "ln": layers.append(nn.LayerNorm(h))
        layers += [act(), nn.Dropout(p.get("dropout", 0.0))]
        d = h
    return nn.Sequential(*layers, nn.Linear(d, 1))


def train_mlp_custom(p, seed=TRAIN_SEED):
    """One PyTorch MLP trained on Train rows only.
    Imbalance: pos_weight / focal loss / random oversampling of Train fails with Gaussian jitter (os_noise).
    Checkpoint: 'last' epoch or the epoch with the best Validation Macro-F1 (threshold tuned on Validation)."""
    assert p.get("impute", "native") != "native", "MLP needs finite inputs"
    torch.manual_seed(seed); torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    pre, Ztr, Zva = make_preprocessing(p)
    pre = {**pre, "scaler": FunctionTransformer().fit(Ztr)}  # scaling is already inside the imputer pipeline
    ytr = y_train.to_numpy()
    tx, vx = torch.tensor(Ztr), torch.tensor(Zva)
    ty = torch.tensor(ytr, dtype=torch.float32)
    net = build_mlp(tx.shape[1], p)
    pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
    E, B = p.get("epochs", 100), p.get("batch", 64)
    n_extra = max(0, int(p.get("os_ratio", 0.0) * len(neg)) - len(pos))
    steps = E * int(np.ceil((len(ytr) + n_extra) / B))
    lr = p.get("lr", 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=p.get("wd", 1e-4))
    sched = {"cos": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps),
             "onecycle": lambda: torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1),
             "none": lambda: None}[p.get("sched", "cos")]()
    pw = torch.tensor(p.get("pos_weight", 1.0)); gamma = p.get("focal", 0.0)
    noise, os_noise, ls = p.get("noise", 0.0), p.get("os_noise", 0.0), p.get("label_smooth", 0.0)
    ckpt = p.get("ckpt", "last")
    history, best = [], (-1.0, None, None)
    for ep in range(E):
        net.train()
        idx = np.concatenate([np.arange(len(ytr)), rng.choice(pos, n_extra, replace=True)]) if n_extra else np.arange(len(ytr))
        is_extra = np.zeros(len(idx), bool); is_extra[len(ytr):] = True
        perm = rng.permutation(len(idx))
        total = 0.0
        for s in range(0, len(idx), B):
            b = perm[s:s + B]
            if len(b) < 2: continue
            xb, yb = tx[idx[b]], ty[idx[b]]
            if noise > 0: xb = xb + noise * torch.randn_like(xb)
            if n_extra and os_noise > 0:
                ex = torch.from_numpy(is_extra[b])
                if bool(ex.any()):
                    xb = xb.clone(); xb[ex] = xb[ex] + os_noise * torch.randn_like(xb[ex])
            yt = yb * (1 - ls) + 0.5 * ls if ls else yb
            logit = net(xb).squeeze(1)
            loss = nn.functional.binary_cross_entropy_with_logits(logit, yt, pos_weight=pw, reduction="none")
            if gamma > 0:
                pt = torch.exp(-nn.functional.binary_cross_entropy_with_logits(logit, yt, reduction="none"))
                loss = loss * (1 - pt) ** gamma
            loss = loss.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if sched is not None: sched.step()
            total += loss.item() * len(b)
        net.eval()
        with torch.no_grad():
            vp = torch.sigmoid(net(vx).squeeze(1)).numpy()
        thr, f1 = fast_threshold(y_val, vp)
        history.append({"Epoch": ep + 1, "Train loss": total / len(idx), "Validation Macro-F1 (tuned thr)": f1})
        if ckpt == "best" and f1 > best[0]:
            best = (f1, ep + 1, copy.deepcopy(net.state_dict()))
    best_epoch = E
    if ckpt == "best":
        net.load_state_dict(best[2]); best_epoch = best[1]
    net.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(net(vx).squeeze(1)).numpy()
    return {"model": net, "preprocessing": pre, "params": {**p, "seed": seed}, "mode": pre["mode"],
            "family": "MLP", "val_prob": val_prob, "history": history, "best_epoch": best_epoch}


def train_any(family, p, seed=TRAIN_SEED):
    return train_xgb(p, seed) if family == "XGBoost" else train_mlp_custom(p, seed)


def val_summary(candidate):
    thr, f1 = fast_threshold(y_val, candidate["val_prob"])
    return {"threshold": thr, "val_macro_f1": f1,
            "val_macro_f1@0.5": evaluate_scores(y_val, candidate["val_prob"], 0.5)[MAIN_METRIC],
            "val_ap": average_precision_score(y_val, candidate["val_prob"])}
