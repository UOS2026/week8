"""Re-evaluate the top-N Optuna trials on fresh CV splits (cv_seed 1, 5-fold x R) to remove the winner's curse.
usage: python scripts/reeval.py <kind> <study> <top_n> <out.jsonl> [n_jobs]"""
import sys, os, json
sys.path.insert(0, 'scripts')
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
import evaluate
from evaluate import cv

kind, study, top_n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
n_jobs = int(sys.argv[5]) if len(sys.argv) > 5 else 50
R = int(os.environ.get('REPEATS', 10))
evaluate._par = evaluate.Parallel(n_jobs=n_jobs, backend='loky')

if __name__ == '__main__':
    storage = f'sqlite:///results/optuna_{study}.db' if os.path.exists(f'results/optuna_{study}.db') else JournalStorage(JournalFileBackend(f'results/optuna_{study}.log'))
    st = optuna.load_study(study_name=study, storage=storage)
    done = [t for t in st.trials if t.value is not None]
    done.sort(key=lambda t: -t.value)
    print(f'{study}: {len(done)} finished trials', flush=True)
    seen = set()
    if os.path.exists(out):
        seen = {(json.loads(l)['study'], json.loads(l)['trial']) for l in open(out)}
    for t in done[:top_n]:
        if (study, t.number) in seen:
            continue
        p = json.loads(t.user_attrs['params_full'])
        r = cv(kind, p, n_repeats=R, cv_seed=1)
        rec = dict(study=study, trial=t.number, search_f1=t.value, kind=kind, params=p, **{f're_{k}': v for k, v in r.items()})
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        print(f"#{t.number:4d} search {t.value:.4f} -> re f1 {r['f1']:.4f}±{r['f1_sd']:.3f} f1x {r['f1x']:.4f} auc {r['auc']:.4f} ap {r['ap']:.4f} ({r['sec']}s)", flush=True)
