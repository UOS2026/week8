"""One-factor ablations around a base config, evaluated on CV (train+val only, cv_seed 1, 5-fold x R).
usage: python scripts/ablate.py <runs.json> <out.jsonl> [n_jobs]
runs.json: {"base": {"mlp": {...}, "xgb": {...}}, "runs": [[name, kind, overrides], ...]}  (override value null -> delete key)"""
import sys, os, json
sys.path.insert(0, 'scripts')
import evaluate
from evaluate import cv

spec, out = json.load(open(sys.argv[1])), sys.argv[2]
n_jobs = int(sys.argv[3]) if len(sys.argv) > 3 else 50
R = int(os.environ.get('REPEATS', 10)); NS = int(os.environ.get('N_SEEDS', 1))
evaluate._par = evaluate.Parallel(n_jobs=n_jobs, backend='loky')

if __name__ == '__main__':
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)['name'] for l in open(out)}
    for name, kind, ov in spec['runs']:
        if name in done:
            continue
        p = dict(spec['base'][kind])
        if ov.get('__replace__'):
            p = {k: v for k, v in ov.items() if k != '__replace__'}
        else:
            for k, v in ov.items():
                if v is None: p.pop(k, None)
                else: p[k] = v
        ns = p.pop('n_seeds', NS)
        r = cv(kind, p, n_repeats=R, cv_seed=1, n_seeds=ns)
        with open(out, 'a') as f:
            f.write(json.dumps(dict(name=name, kind=kind, params=p, n_seeds=ns, **r)) + '\n')
        print(f"{name:34s} f1 {r['f1']:.4f}±{r['f1_sd']:.3f} f1x {r['f1x']:.4f} f1@.5 {r['f1_05']:.4f} posF1 {r['f1_pos']:.3f} "
              f"auc {r['auc']:.4f} ap {r['ap']:.4f} ({r['sec']}s)", flush=True)
