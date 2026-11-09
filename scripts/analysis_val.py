"""Validation-only analysis for the Results Report (never builds X_test).
Final configurations of both families (results/steps.json, last step), seeds 42-46:
confusion counts, bootstrap CI of Validation Macro-F1, threshold sensitivity, which Validation fails each model catches,
MLP training curve, XGBoost gain importance, and the distribution of the Optuna trial scores.
usage: python scripts/analysis_val.py  -> results/analysis_val.json + printout"""
import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
import v2

optuna.logging.set_verbosity(optuna.logging.WARNING)
steps = json.load(open('results/steps.json'))
yv = v2.y_val.to_numpy()
rng = np.random.default_rng(0)
out = {}


def counts(y, pred):
    return dict(TN=int(((pred == 0) & (y == 0)).sum()), FP=int(((pred == 1) & (y == 0)).sum()),
                FN=int(((pred == 0) & (y == 1)).sum()), TP=int(((pred == 1) & (y == 1)).sum()))


def macro(y, pred):
    f = []
    for c in (1, 0):
        tp = np.sum((pred == c) & (y == c)); fp = np.sum((pred == c) & (y != c)); fn = np.sum((pred != c) & (y == c))
        f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


cands = {}
for fam in ['XGBoost', 'MLP']:
    st = steps[fam][-1]
    per_seed = []
    for seed in [42, 43, 44, 45, 46]:
        cand, s = v2.run_config(fam, st['cfg'], seed, v2.GRID_PROVIDED)
        per_seed.append({'seed': seed, 'threshold': s['threshold'], 'f1': s['f1_tuned'], 'ap': s['ap'],
                         'best_epoch': s.get('best_epoch'), **counts(yv, (cand['val_prob'] >= s['threshold']).astype(int))})
        if seed == 42:
            cands[fam] = (cand, s['threshold'])
    cand, thr = cands[fam]
    p = cand['val_prob']; pred = (p >= thr).astype(int)
    boot = []
    for _ in range(5000):
        i = rng.integers(0, len(yv), len(yv))
        boot.append(macro(yv[i], pred[i]))
    sens = {f'{t:.2f}': macro(yv, (p >= t).astype(int)) for t in np.round(np.arange(0.01, 1.0, 0.01), 2)}
    fails = np.where(yv == 1)[0]
    rank = pd.Series(p).rank(ascending=False).to_numpy()
    info = {'threshold': thr, 'f1': macro(yv, pred), **counts(yv, pred), 'predicted_fail': int(pred.sum()),
            'boot_ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], 'boot_sd': float(np.std(boot)),
            'n_columns': len(cand['preprocessing']['columns']), 'per_seed': per_seed,
            'fail_probs': [float(x) for x in p[fails]], 'fail_ranks': [int(x) for x in rank[fails]],
            'pass_prob_quantiles': {q: float(np.quantile(p[yv == 0], q)) for q in [0.5, 0.9, 0.95, 0.99]},
            'fail_prob_median': float(np.median(p[fails])), 'threshold_curve': sens}
    if fam == 'MLP':
        h = pd.DataFrame(cand['history'])
        info['best_epoch'] = cand['best_epoch']
        info['curve'] = {int(e): round(float(v), 4) for e, v in zip(h.Epoch, h['Validation score']) if e % 10 == 0 or e == cand['best_epoch']}
        info['train_loss'] = {int(e): round(float(v), 4) for e, v in zip(h.Epoch, h['Train loss']) if e % 30 == 0 or e == 1}
    else:
        imp = pd.Series(cand['model'].get_booster().get_score(importance_type='gain')).sort_values(ascending=False)
        cols = cand['preprocessing']['columns']
        imp.index = [cols[int(k[1:])] if k.startswith('f') and k[1:].isdigit() else k for k in imp.index]
        info['n_trees'] = int(cand['model'].get_booster().num_boosted_rounds())
        info['n_features_used'] = int(len(imp))
        info['top_gain'] = {k: round(float(v), 3) for k, v in imp.head(10).items()}
    out[fam] = info

# which Validation fails each final model catches (seed-42 instances)
caught = {fam: set(np.where((cands[fam][0]['val_prob'] >= cands[fam][1]) & (yv == 1))[0]) for fam in cands}
out['overlap'] = {'both': len(caught['XGBoost'] & caught['MLP']), 'xgb_only': len(caught['XGBoost'] - caught['MLP']),
                  'mlp_only': len(caught['MLP'] - caught['XGBoost']), 'neither': int(10 - len(caught['XGBoost'] | caught['MLP']))}
fp = {fam: set(np.where((cands[fam][0]['val_prob'] >= cands[fam][1]) & (yv == 0))[0]) for fam in cands}
out['overlap_fp'] = {'both': len(fp['XGBoost'] & fp['MLP']), 'xgb': len(fp['XGBoost']), 'mlp': len(fp['MLP'])}
out['val_rank_corr_spearman'] = float(pd.Series(cands['XGBoost'][0]['val_prob']).corr(pd.Series(cands['MLP'][0]['val_prob']), method='spearman'))

# Optuna score distribution (seed-mean Validation Macro-F1 of every trial)
for fam, study in [('XGBoost', 'opt_xgb'), ('MLP', 'opt_mlp')]:
    st = optuna.load_study(study_name=study, storage=JournalStorage(JournalFileBackend(f'results/optuna_{study}.log')))
    v = np.array([t.value for t in st.trials if t.value is not None])
    s42 = np.array([t.user_attrs['seed42'] for t in st.trials if t.value is not None])
    manual = [t.value for t in st.trials if t.number == 0][0]
    out[f'optuna_{fam}'] = {'n': int(len(v)), 'manual_best (trial 0)': float(manual), 'max': float(v.max()),
                            'q50': float(np.median(v)), 'q90': float(np.quantile(v, 0.9)), 'q99': float(np.quantile(v, 0.99)),
                            'n_above_manual': int((v > manual + 1e-12).sum()), 'n_at_max': int((v >= v.max() - 1e-12).sum()),
                            'top10_mean': float(np.sort(v)[-10:].mean()),
                            'seed42_vs_mean_corr': float(np.corrcoef(v, s42)[0, 1])}

json.dump(out, open('results/analysis_val.json', 'w'), indent=1)
for k, v in out.items():
    if isinstance(v, dict):
        print('==', k)
        for kk, vv in v.items():
            if kk not in ('threshold_curve',):
                print('  ', kk, vv)
for fam in ['XGBoost', 'MLP']:
    c = out[fam]['threshold_curve']
    keys = [k for k in c if abs(float(k) - out[fam]['threshold']) <= 0.105]
    print(fam, 'threshold curve near selected:', {k: round(c[k], 4) for k in keys})
