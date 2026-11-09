"""Preprocessing + MLP (PyTorch) + XGBoost fit/predict, all leakage-free per fold."""
import numpy as np, functools, warnings
from pathlib import Path
from joblib import Memory
warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parents[1]
mem = Memory(ROOT / '.cache', verbose=0)


@functools.lru_cache(maxsize=1)
def data():
    import sys; sys.path.insert(0, str(Path(__file__).parent))
    from common import load
    return load()


# ---------------------------------------------------------------- preprocessing
@mem.cache
def _impute(tr, te, miss_thr, scale, impute, seed):
    """fit on rows tr only. returns (Ztr, Zte, kept_cols, miss_frac_kept). Indices are global row ids."""
    from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
    from sklearn.impute import SimpleImputer, KNNImputer
    from sklearn.experimental import enable_iterative_imputer  # noqa
    from sklearn.impute import IterativeImputer
    X, _ = data()
    Xtr, Xte = X[tr], X[te]
    miss = np.isnan(Xtr).mean(0)
    with np.errstate(all='ignore'):
        sd = np.nanstd(Xtr, 0)
    keep = np.flatnonzero(np.nan_to_num(sd) > 1e-9)
    keep = keep[miss[keep] <= miss_thr]
    Xtr, Xte = Xtr[:, keep], Xte[:, keep]
    sc = {'standard': StandardScaler(), 'robust': RobustScaler(quantile_range=(5, 95)),
          'quantile': QuantileTransformer(output_distribution='normal', n_quantiles=min(500, len(tr)), random_state=seed)}[scale]
    Xtr = sc.fit_transform(Xtr); Xte = sc.transform(Xte)
    if impute in ('mean', 'median'):
        im = SimpleImputer(strategy=impute)
    elif impute == 'zero':
        im = SimpleImputer(strategy='constant', fill_value=0.0)
    elif impute.startswith('knn'):
        im = KNNImputer(n_neighbors=int(impute[3:] or 5))
    elif impute == 'iter':
        from sklearn.linear_model import BayesianRidge
        im = IterativeImputer(estimator=BayesianRidge(), max_iter=5, n_nearest_features=40, random_state=seed, skip_complete=True)
    elif impute == 'dae':
        Ztr, Zte = _dae_impute(Xtr, Xte, seed)
        return Ztr, Zte, keep, miss[keep]
    else:
        raise ValueError(impute)
    Ztr = im.fit_transform(Xtr); Zte = im.transform(Xte)
    return Ztr.astype(np.float32), Zte.astype(np.float32), keep, miss[keep]


def _dae_impute(Xtr, Xte, seed, epochs=300):
    """deep-learning imputer: denoising autoencoder trained to reconstruct observed entries
    from inputs with extra random masking; missing entries are filled with its reconstruction."""
    import torch, torch.nn as nn
    torch.set_num_threads(1); torch.manual_seed(seed)
    mtr, mte = ~np.isnan(Xtr), ~np.isnan(Xte)
    col_mean = np.nanmean(Xtr, 0)
    f = lambda X, m: np.where(m, X, col_mean)
    A = torch.tensor(f(Xtr, mtr), dtype=torch.float32); M = torch.tensor(mtr, dtype=torch.float32)
    d = A.shape[1]
    net = nn.Sequential(nn.Linear(2 * d, 256), nn.GELU(), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 256), nn.GELU(), nn.Linear(256, d))
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    mu = torch.tensor(col_mean, dtype=torch.float32)
    for ep in range(epochs):
        perm = torch.randperm(len(A))
        for b in perm.split(128):
            x, m = A[b], M[b]
            drop = (torch.rand_like(m) < 0.2).float() * m
            mi = m - drop
            xin = torch.where(mi > 0, x, mu.expand_as(x))
            rec = net(torch.cat([xin, mi], 1))
            loss = (((rec - x) ** 2) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()

    def fill(X, m):
        x = torch.tensor(f(X, m), dtype=torch.float32); mm = torch.tensor(m, dtype=torch.float32)
        with torch.no_grad():
            rec = net(torch.cat([x, mm], 1)).numpy()
        return np.where(m, X, rec).astype(np.float32)
    return fill(Xtr, mtr), fill(Xte, mte)


def _select(Ztr, ytr, Zte, method, k, seed):
    if method == 'none' or k is None or k >= Ztr.shape[1]:
        return Ztr, Zte
    if method == 'pca':
        from sklearn.decomposition import PCA
        p = PCA(n_components=k, whiten=True, random_state=seed).fit(Ztr)
        return p.transform(Ztr).astype(np.float32), p.transform(Zte).astype(np.float32)
    if method == 'f':
        from sklearn.feature_selection import f_classif
        s = np.nan_to_num(f_classif(Ztr, ytr)[0])
    elif method == 'mi':
        from sklearn.feature_selection import mutual_info_classif
        s = mutual_info_classif(Ztr, ytr, random_state=seed)
    elif method == 'l1':
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(penalty='l1', C=0.05, solver='liblinear', class_weight='balanced', max_iter=2000).fit(Ztr, ytr)
        s = np.abs(lr.coef_[0])
    elif method == 'xgb':
        import xgboost as xgb
        m = xgb.XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5,
                              scale_pos_weight=(ytr == 0).sum() / max(1, ytr.sum()), n_jobs=1, random_state=seed, tree_method='hist')
        m.fit(Ztr, ytr)
        g = m.get_booster().get_score(importance_type='gain')
        s = np.array([g.get(f'f{i}', 0.0) for i in range(Ztr.shape[1])])
    else:
        raise ValueError(method)
    top = np.argsort(-s, kind='stable')[:k]
    return Ztr[:, top], Zte[:, top]


def prep(tr, te, p, seed=0):
    """p: dict with miss_thr, scale, impute, clip, select, k, ind_thr"""
    X, y = data()
    Ztr, Zte, keep, miss = _impute(tr, te, p.get('miss_thr', 0.5), p.get('scale', 'standard'), p.get('impute', 'median'), 0)
    c = p.get('clip')
    if c:
        Ztr, Zte = np.clip(Ztr, -c, c), np.clip(Zte, -c, c)
    Ztr, Zte = _select(Ztr, y[tr], Zte, p.get('select', 'none'), p.get('k'), 0)
    it = p.get('ind_thr')
    if it is not None:
        if p.get('ind_all'):  # indicators also for columns dropped by miss_thr (missingness pattern as a feature)
            m_all = np.isnan(X[tr]).mean(0)
            cols = np.flatnonzero((m_all > it) & (m_all < 1.0))
        else:
            cols = keep[miss > it]
        Ztr = np.hstack([Ztr, np.isnan(X[np.ix_(tr, cols)]).astype(np.float32)])
        Zte = np.hstack([Zte, np.isnan(X[np.ix_(te, cols)]).astype(np.float32)])
    return Ztr, Zte


# ---------------------------------------------------------------- MLP
def mlp_fit_predict(Ztr, ytr, Zte, p, seed):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.set_num_threads(1)
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    if p.get('smote', 0) > 0:
        from imblearn.over_sampling import SMOTE
        Ztr, ytr = SMOTE(sampling_strategy=p['smote'], k_neighbors=5, random_state=seed).fit_resample(Ztr, ytr)
    d = Ztr.shape[1]
    act = {'relu': nn.ReLU, 'gelu': nn.GELU, 'silu': nn.SiLU}[p.get('act', 'relu')]
    layers = [nn.Dropout(p['in_drop'])] if p.get('in_drop', 0) > 0 else []
    h_in = d
    for i in range(p.get('n_layers', 2)):
        h = max(8, int(p.get('width', 128) * (p.get('taper', 1.0) ** i)))
        layers.append(nn.Linear(h_in, h))
        if p.get('norm') == 'bn': layers.append(nn.BatchNorm1d(h))
        elif p.get('norm') == 'ln': layers.append(nn.LayerNorm(h))
        layers += [act(), nn.Dropout(p.get('dropout', 0.0))]
        h_in = h
    layers.append(nn.Linear(h_in, 1))
    net = nn.Sequential(*layers)
    X = torch.tensor(Ztr, dtype=torch.float32); Y = torch.tensor(ytr, dtype=torch.float32)
    pos, neg = np.flatnonzero(ytr == 1), np.flatnonzero(ytr == 0)
    E, B = p.get('epochs', 100), p.get('batch', 64)
    os_r = p.get('os_ratio', 0.0)  # random oversampling of minority to pos/neg = os_r (+ gaussian jitter os_noise)
    n_extra = max(0, int(os_r * len(neg)) - len(pos))
    steps = E * int(np.ceil((len(ytr) + n_extra) / B))
    lr = p.get('lr', 1e-3)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=p.get('wd', 1e-4))
    sch = p.get('sched', 'cos')
    if sch == 'onecycle':
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    elif sch == 'cos':
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    else:
        sched = None
    pw = torch.tensor(p.get('pos_weight', 1.0)); gamma = p.get('focal', 0.0)
    noise = p.get('noise', 0.0); os_noise = p.get('os_noise', 0.0); ls = p.get('label_smooth', 0.0)
    for ep in range(E):
        net.train()
        idx = np.concatenate([np.arange(len(ytr)), rng.choice(pos, n_extra, replace=True)]) if n_extra else np.arange(len(ytr))
        is_extra = np.zeros(len(idx), bool); is_extra[len(ytr):] = True
        perm = rng.permutation(len(idx))
        for s in range(0, len(idx), B):
            b = perm[s:s + B]
            if len(b) < 2: continue
            xb, yb = X[idx[b]], Y[idx[b]]
            if noise > 0: xb = xb + noise * torch.randn_like(xb)
            if n_extra and os_noise > 0:
                ex = torch.from_numpy(is_extra[b])
                if bool(ex.any()):
                    xb = xb.clone(); xb[ex] = xb[ex] + os_noise * torch.randn_like(xb[ex])
            yt = yb * (1 - ls) + 0.5 * ls if ls else yb
            logit = net(xb).squeeze(1)
            bce = F.binary_cross_entropy_with_logits(logit, yt, pos_weight=pw, reduction='none')
            if gamma > 0:
                pt = torch.exp(-F.binary_cross_entropy_with_logits(logit, yt, reduction='none'))
                bce = bce * (1 - pt) ** gamma
            loss = bce.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            if sched is not None: sched.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Zte, dtype=torch.float32)).squeeze(1)).numpy()


# ---------------------------------------------------------------- XGBoost
XGB_KEYS = ['n_estimators', 'learning_rate', 'max_depth', 'min_child_weight', 'subsample', 'colsample_bytree', 'colsample_bylevel',
            'colsample_bynode', 'gamma', 'reg_lambda', 'reg_alpha', 'scale_pos_weight', 'max_delta_step', 'max_bin', 'grow_policy', 'max_leaves']


def xgb_fit_predict(Xtr, ytr, Xte, p, seed):
    import xgboost as xgb
    if p.get('smote', 0) > 0:
        from imblearn.over_sampling import SMOTE
        Xtr, ytr = SMOTE(sampling_strategy=p['smote'], k_neighbors=5, random_state=seed).fit_resample(Xtr, ytr)
    kw = {k: p[k] for k in XGB_KEYS if k in p}
    m = xgb.XGBClassifier(tree_method='hist', n_jobs=1, random_state=seed, eval_metric='logloss', **kw)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def xgb_input(tr, te, p):
    """XGB features: prep='raw' -> native NaN handling (only constant columns dropped), else the MLP prep dict."""
    X, y = data()
    pp = p.get('prep', 'raw')
    if pp == 'raw':
        with np.errstate(all='ignore'):
            sd = np.nanstd(X[tr], 0)
        miss = np.isnan(X[tr]).mean(0)
        keep = np.flatnonzero((np.nan_to_num(sd) > 1e-9) & (miss <= p.get('miss_thr', 1.0)))
        Xtr, Xte = X[np.ix_(tr, keep)], X[np.ix_(te, keep)]
        if p.get('select', 'none') != 'none':
            Xtr, Xte = _select(Xtr, y[tr], Xte, p['select'], p.get('k'), 0)
        return Xtr, Xte
    return prep(tr, te, pp)


# ---------------------------------------------------------------- one fold
def run_fold(kind, p, tr, te, n_seeds=1, seed0=0):
    _, y = data()
    if kind == 'mlp':
        Ztr, Zte = prep(tr, te, p)
        return np.mean([mlp_fit_predict(Ztr, y[tr], Zte, p, seed0 + s) for s in range(n_seeds)], 0)
    if kind == 'xgb':
        Xtr, Xte = xgb_input(tr, te, p)
        return np.mean([xgb_fit_predict(Xtr, y[tr], Xte, p, seed0 + s) for s in range(n_seeds)], 0)
    if kind == 'logreg':
        from sklearn.linear_model import LogisticRegression
        Ztr, Zte = prep(tr, te, p)
        return LogisticRegression(C=p.get('C', 0.1), class_weight='balanced', max_iter=5000).fit(Ztr, y[tr]).predict_proba(Zte)[:, 1]
    raise ValueError(kind)
