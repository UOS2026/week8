"""XGBoost vs MLP under the same conditions (Validation only, seeds 42-46, Train-only fitting).
Conditions: supplied baselines @0.5 / supplied + Validation threshold / both on the MLP-final input / both on the
XGBoost-final input / each family's own final setting. Also a paired bootstrap over Validation rows for the seed-42
instances (difference in Macro-F1 at each model's own Validation threshold).
usage: python scripts/same_condition.py [n_jobs]"""
import sys, os, json, copy, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from ladder import SEEDS

n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
steps = json.load(open('results/steps.json'))
final = {f: steps[f][-1] for f in steps}


def with_input(fam, cfg, src):
    """cfg of family `fam` with the input pipeline (columns / imputation / scaling) of src cfg."""
    c = copy.deepcopy(cfg)
    c['miss_thr'] = src.get('miss_thr', 1.0)
    c['pre_scale'] = src.get('pre_scale')
    mode = src.get('mode', 'native')
    c['mode'] = 'median' if (fam == 'MLP' and mode == 'native') else mode
    if fam == 'MLP':
        c.setdefault('params', {})['clip'] = src.get('params', {}).get('clip', 0)
    return c


def run(fam, cfg, seed, grid):
    import v2
    cand, s = v2.run_config(fam, cfg, seed, v2.GRID_FINE if grid == 'fine' else v2.GRID_PROVIDED)
    return s, (cand['val_prob'] if seed == 42 else None)


conds = [
    ('supplied baselines, threshold 0.5', {f: (steps[f][0]['cfg'], 'provided', 'f1_at_0.5') for f in steps}),
    ('supplied baselines + Validation threshold', {f: (steps[f][1]['cfg'], 'provided', 'f1_tuned') for f in steps}),
    ('same input = MLP final preprocessing', {'XGBoost': (with_input('XGBoost', final['XGBoost']['cfg'], final['MLP']['cfg']), 'provided', 'f1_tuned'),
                                              'MLP': (final['MLP']['cfg'], 'provided', 'f1_tuned')}),
    ('same input = XGBoost final preprocessing', {'XGBoost': (final['XGBoost']['cfg'], 'provided', 'f1_tuned'),
                                                  'MLP': (with_input('MLP', final['MLP']['cfg'], final['XGBoost']['cfg']), 'provided', 'f1_tuned')}),
    ('each family final setting', {f: (final[f]['cfg'], final[f]['grid'], 'f1_tuned') for f in steps}),
]
jobs = [(ci, f, cfg, grid, score, s) for ci, (_, d) in enumerate(conds) for f, (cfg, grid, score) in d.items() for s in SEEDS]
res = Parallel(n_jobs=n_jobs)(delayed(run)(f, cfg, s, grid) for ci, f, cfg, grid, score, s in jobs)

import v2
yv = v2.y_val.to_numpy()


def macro(y, pred):
    out = []
    for c in (1, 0):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        out.append(2 * tp / max(2 * tp + fp + fn, 1))
    return np.mean(out)


rows, rng = [], np.random.default_rng(0)
for ci, (name, d) in enumerate(conds):
    per = {}
    for (cj, f, cfg, grid, score, s), (summ, prob) in zip(jobs, res):
        if cj != ci: continue
        per.setdefault(f, {'scores': [], 'prob42': None, 'thr42': None})
        per[f]['scores'].append(summ[score])
        if s == 42:
            per[f]['prob42'] = prob; per[f]['thr42'] = summ['threshold'] if score == 'f1_tuned' else 0.5
    dx = np.array(per['XGBoost']['scores']) - np.array(per['MLP']['scores'])
    px = (per['XGBoost']['prob42'] >= per['XGBoost']['thr42']).astype(int)
    pm = (per['MLP']['prob42'] >= per['MLP']['thr42']).astype(int)
    boot = []
    for _ in range(5000):
        i = rng.integers(0, len(yv), len(yv))
        boot.append(macro(yv[i], px[i]) - macro(yv[i], pm[i]))
    boot = np.array(boot)
    rows.append({'Condition': name,
                 'XGBoost (seed mean)': np.mean(per['XGBoost']['scores']), 'XGBoost sd': np.std(per['XGBoost']['scores']),
                 'MLP (seed mean)': np.mean(per['MLP']['scores']), 'MLP sd': np.std(per['MLP']['scores']),
                 'XGB - MLP (seed mean)': dx.mean(), 'XGB wins (of 5 seeds)': int((dx > 0).sum()),
                 'seed42 XGB': macro(yv, px), 'seed42 MLP': macro(yv, pm),
                 'bootstrap 95% CI of seed42 diff': f'[{np.percentile(boot, 2.5):+.3f}, {np.percentile(boot, 97.5):+.3f}]',
                 'P(XGB > MLP) bootstrap': float((boot > 0).mean())})
df = pd.DataFrame(rows)
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 20)
print(df.round(4).to_string(index=False))
df.to_csv('results/same_condition.csv', index=False)
json.dump({c[0]: {f: c[1][f][0] for f in c[1]} for c in conds}, open('results/same_condition_cfgs.json', 'w'), indent=1, default=str)
