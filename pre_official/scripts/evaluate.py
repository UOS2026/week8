"""CV evaluation on train+val (80%, test never touched) with OOF threshold tuning."""
import numpy as np, json, time, sys
from pathlib import Path
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
from common import load, split, macro_f1, best_threshold, cv_splits
from models import run_fold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

X, Y = load()
I_TR, I_VA, I_TE = split(X, Y)
I_TRV = np.sort(np.concatenate([I_TR, I_VA]))
_par = None


def par(n_jobs=15):
    global _par
    if _par is None:
        _par = Parallel(n_jobs=n_jobs, backend='loky')
    return _par


def summarize(y, S):
    """S: (n_rep, n) OOF scores -> oracle-thr macro F1 per repeat, cross-repeat-thr F1, AUC, AP."""
    th, f1o, auc, ap, f05 = [], [], [], [], []
    for s in S:
        t, f = best_threshold(y, s); th.append(t); f1o.append(f)
        auc.append(roc_auc_score(y, s)); ap.append(average_precision_score(y, s)); f05.append(macro_f1(y, (s >= 0.5).astype(int)))
    th = np.array(th)
    f1x = [macro_f1(y, (S[r] >= np.median(np.delete(th, r))).astype(int)) for r in range(len(S))] if len(S) > 1 else f1o
    pos_f1 = [f1_score(y, (S[r] >= th[r]).astype(int)) for r in range(len(S))]
    return dict(f1=float(np.mean(f1o)), f1_sd=float(np.std(f1o)), f1x=float(np.mean(f1x)), f1_pos=float(np.mean(pos_f1)),
                auc=float(np.mean(auc)), ap=float(np.mean(ap)), f1_05=float(np.mean(f05)), thr=float(np.median(th)))


def cv(kind, p, idx=None, n_splits=5, n_repeats=3, cv_seed=0, n_seeds=1, return_scores=False):
    idx = I_TRV if idx is None else idx
    y = Y[idx]
    sp = cv_splits(y, n_splits, n_repeats, cv_seed)
    t0 = time.time()
    out = par()(delayed(run_fold)(kind, p, idx[a], idx[b], n_seeds) for a, b in sp)
    S = np.zeros((n_repeats, len(idx)))
    for f, ((a, b), s) in enumerate(zip(sp, out)):
        S[f // n_splits, b] = s
    r = summarize(y, S); r['sec'] = round(time.time() - t0, 1)
    return (r, S) if return_scores else r


def val_check(kind, p, n_seeds=1, n_repeats=3):
    """train on train(70%) only; threshold from train OOF CV; score the fixed val(10%) split."""
    r, S = cv(kind, p, idx=I_TR, n_repeats=n_repeats, n_seeds=n_seeds, return_scores=True)
    s = run_fold(kind, p, I_TR, I_VA, n_seeds)
    yv = Y[I_VA]
    return dict(val_f1=macro_f1(yv, (s >= r['thr']).astype(int)), val_auc=roc_auc_score(yv, s), val_ap=average_precision_score(yv, s),
                val_f1_oracle=best_threshold(yv, s)[1], thr=r['thr'], train_cv_f1=r['f1'])


def log(name, kind, p, r, path='results/log.jsonl'):
    with open(Path(__file__).resolve().parents[1] / path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(name=name, kind=kind, params=p, **r)) + '\n')
    print(f"{name:40s} f1 {r['f1']:.4f}±{r['f1_sd']:.3f} f1x {r['f1x']:.4f} posF1 {r['f1_pos']:.3f} "
          f"auc {r['auc']:.4f} ap {r['ap']:.4f} f1@.5 {r['f1_05']:.3f} ({r['sec']}s)", flush=True)
