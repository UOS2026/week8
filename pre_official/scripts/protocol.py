"""Full pipeline = (CV on the fit set -> OOF threshold) + final scorer -> predict eval set.
Final scorer modes:  'refit'   = one model (n_seeds avg) refit on the whole fit set
                     'foldens' = average of the CV fold models (same models that produced the OOF scores)
nested(): honest estimate of the pipeline by an outer CV on train+val (test untouched).
val_eval(): fit on train(70%), score val(10%).   test_eval(): fit on train+val(80%), score test(20%) -- FINAL ONLY."""
import numpy as np, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import evaluate
from evaluate import X, Y, I_TR, I_VA, I_TE, I_TRV, par, summarize
from common import macro_f1, cv_splits
from models import run_fold
from joblib import delayed
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold


def fit_final(kind, p, idx_fit, idx_eval, n_seeds=1, n_repeats=5, cv_seed=1, n_splits=5):
    y = Y[idx_fit]
    sp = cv_splits(y, n_splits, n_repeats, cv_seed)
    tasks = [delayed(run_fold)(kind, p, idx_fit[a], np.concatenate([idx_fit[b], idx_eval]), n_seeds) for a, b in sp]
    tasks.append(delayed(run_fold)(kind, p, idx_fit, idx_eval, n_seeds, 1000))  # refit (different seeds from CV models)
    out = par()(tasks)
    S = np.zeros((n_repeats, len(idx_fit)))
    E = []
    for f, ((a, b), s) in enumerate(zip(sp, out[:-1])):
        S[f // n_splits, b] = s[:len(b)]
        E.append(s[len(b):])
    r = summarize(y, S)
    # OOF-optimal predicted-positive rate (for the diagnostic rate-threshold variant)
    rates = []
    for s in S:
        from common import best_threshold
        t, _ = best_threshold(y, s); rates.append(np.mean(s >= t))
    r['rate'] = float(np.median(rates))
    return {'refit': out[-1], 'foldens': np.mean(E, 0)}, r['thr'], r


def metrics(y, s, thr):
    pred = (s >= thr).astype(int)
    return dict(macro_f1=macro_f1(y, pred), f1_fail=f1_score(y, pred, zero_division=0), auc=roc_auc_score(y, s),
                ap=average_precision_score(y, s), thr=float(thr), cm=confusion_matrix(y, pred).tolist())


def nested(kind, p, n_seeds=1, outer_repeats=2, outer_seed=7, inner_repeats=3):
    res = {m: [] for m in ('refit', 'foldens', 'refit_rate', 'foldens_rate')}
    for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=outer_repeats, random_state=outer_seed).split(I_TRV, Y[I_TRV]):
        sc, thr, r = fit_final(kind, p, I_TRV[a], I_TRV[b], n_seeds, inner_repeats)
        yb = Y[I_TRV[b]]
        for m in ('refit', 'foldens'):
            res[m].append(metrics(yb, sc[m], thr))
            res[m + '_rate'].append(metrics(yb, sc[m], np.quantile(sc[m], 1 - r['rate'])))  # transductive, diagnostic only
    out = {}
    for m, L in res.items():
        f = np.array([q['macro_f1'] for q in L])
        out[m] = dict(f1=float(f.mean()), f1_sd=float(f.std()), f1_fail=float(np.mean([q['f1_fail'] for q in L])),
                      auc=float(np.mean([q['auc'] for q in L])), ap=float(np.mean([q['ap'] for q in L])), folds=f.tolist())
    return out


def val_eval(kind, p, n_seeds=1, n_repeats=5, mode='refit'):
    sc, thr, r = fit_final(kind, p, I_TR, I_VA, n_seeds, n_repeats)
    return dict(**metrics(Y[I_VA], sc[mode], thr), score_mode=mode, train_cv_f1=r['f1'])


def test_eval(kind, p, n_seeds=1, n_repeats=5, mode='refit'):
    sc, thr, r = fit_final(kind, p, I_TRV, I_TE, n_seeds, n_repeats)
    return dict(**metrics(Y[I_TE], sc[mode], thr), score_mode=mode, trainval_cv_f1=r['f1']), sc[mode]
