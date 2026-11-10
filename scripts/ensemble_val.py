"""Academic side analysis (NOT the final predictor; the assignment forbids a cross-family ensemble).
How complementary are the two final models? Validation only — X_test is never built here.
For each training seed 42-46: train the final XGBoost and the final MLP, take each model's own Validation threshold
(supplied rule), and combine them by
  OR   : fail if either model says fail (no new parameter: both thresholds are the ones already chosen)
  AND  : fail only if both say fail
  RANK : average of the two Validation percentile ranks; AP (threshold-free) and Macro-F1 at a threshold chosen by the
         supplied rule on Validation (so optimistic, like every Validation number here)
usage: python scripts/ensemble_val.py  -> results/ensemble_val.json"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score
import v2

steps = json.load(open('results/steps.json'))
yv = v2.y_val.to_numpy()
rng = np.random.default_rng(0)


def stats(pred):
    tp = int(((pred == 1) & (yv == 1)).sum()); fp = int(((pred == 1) & (yv == 0)).sum())
    fn = int(((pred == 0) & (yv == 1)).sum()); tn = int(((pred == 0) & (yv == 0)).sum())
    f = (2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fn + fp, 1)) / 2
    return {'macro': f, 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn}


def boot_ci(pred):
    b = []
    for _ in range(5000):
        i = rng.integers(0, len(yv), len(yv))
        y, p = yv[i], pred[i]
        tp = ((p == 1) & (y == 1)).sum(); fp = ((p == 1) & (y == 0)).sum(); fn = ((p == 0) & (y == 1)).sum(); tn = ((p == 0) & (y == 0)).sum()
        b.append((2 * tp / max(2 * tp + fp + fn, 1) + 2 * tn / max(2 * tn + fn + fp, 1)) / 2)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


rows, keep = [], {}
for seed in [42, 43, 44, 45, 46]:
    out = {}
    for fam in ['XGBoost', 'MLP']:
        cand, s = v2.run_config(fam, steps[fam][-1]['cfg'], seed, v2.GRID_PROVIDED)
        out[fam] = (cand['val_prob'], s['threshold'])
    px, tx = out['XGBoost']; pm, tm = out['MLP']
    dx, dm = (px >= tx).astype(int), (pm >= tm).astype(int)
    rank = (pd.Series(px).rank(pct=True) + pd.Series(pm).rank(pct=True)).to_numpy() / 2
    thr, macro_rank = v2.fast_threshold(yv, rank, v2.GRID_PROVIDED)[:2]
    r = {'seed': seed, 'XGBoost': stats(dx), 'MLP': stats(dm), 'OR': stats(dx | dm), 'AND': stats(dx & dm),
         'RANK_macro': float(macro_rank), 'RANK_thr': float(thr),
         'AP_xgb': float(average_precision_score(yv, px)), 'AP_mlp': float(average_precision_score(yv, pm)),
         'AP_rank': float(average_precision_score(yv, rank)),
         'rank_corr': float(pd.Series(px).corr(pd.Series(pm), method='spearman'))}
    rows.append(r)
    if seed == 42:
        keep = {'OR_ci': boot_ci(dx | dm), 'MLP_ci': boot_ci(dm)}
    print(seed, {k: (round(v['macro'], 4), v['TP'], v['FP']) if isinstance(v, dict) else round(v, 4) for k, v in r.items() if k != 'seed'})

mean = {k: float(np.mean([r[k]['macro'] for r in rows])) for k in ['XGBoost', 'MLP', 'OR', 'AND']}
mean.update({k: float(np.mean([r[k] for r in rows])) for k in ['RANK_macro', 'AP_xgb', 'AP_mlp', 'AP_rank', 'rank_corr']})
sd = {k: float(np.std([r[k]['macro'] for r in rows])) for k in ['XGBoost', 'MLP', 'OR', 'AND']}
print('seed mean', {k: round(v, 4) for k, v in mean.items()})
print('seed sd', {k: round(v, 4) for k, v in sd.items()})
print('seed-42 bootstrap CI', keep)
json.dump({'per_seed': rows, 'mean': mean, 'sd': sd, **keep}, open('results/ensemble_val.json', 'w'), indent=1)
