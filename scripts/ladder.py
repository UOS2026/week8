"""Step-by-step improvement ladder, starting from the supplied baselines.
Each stage changes ONE kind of setting of the current best configuration; the variant with the highest mean
Validation Macro-F1 (Validation-selected threshold, 5 training seeds 42-46) is kept only if it beats the current best.
All fitting on Train only; Validation only for selection; Test never loaded.
usage: python scripts/ladder.py <XGBoost|MLP> [n_jobs]"""
import sys, os, json, copy, time, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings('ignore')
import numpy as np
from joblib import Parallel, delayed

SEEDS = [42, 43, 44, 45, 46]
NPOS_NEG = 1023 / 73  # Train N_pass / N_fail = 14.01 (supplied `positive_weight`)


def _one(family, cfg, seed, grid_name):
    import warnings; warnings.filterwarnings('ignore')
    import v2
    grid = v2.GRID_FINE if grid_name == 'fine' else v2.GRID_PROVIDED
    _, s = v2.run_config(family, cfg, seed, grid)
    return s


def grid_product(**axes):
    keys = list(axes)
    out = [{}]
    for k in keys:
        out = [{**o, k: v} for o in out for v in axes[k]]
    return out


def P(**kw):  # patch on params
    return {'params': kw}


XGB_STAGES = [
    ('class weight (scale_pos_weight)', [P(scale_pos_weight=v) for v in [1, 2, 3.74, 7, NPOS_NEG, 20, 30]]),
    ('missing values / high-missing columns', [{'mode': m, 'miss_thr': t} for m in ['native', 'median', 'mean'] for t in [1.0, 0.5, 0.2, 0.05]]
     + [{'mode': 'knn5', 'miss_thr': t} for t in [0.5, 0.05]]),
    ('tree depth', [P(max_depth=v) for v in [1, 2, 3, 4, 5, 6, 8]]),
    ('trees x learning rate', [P(n_estimators=n, learning_rate=l) for n, l in
                               [(150, .05), (300, .05), (600, .05), (300, .02), (600, .02), (1200, .01), (100, .1), (300, .1), (1000, .005)]]),
    ('row / column subsampling', [P(**d) for d in grid_product(subsample=[0.5, 0.7, 0.8, 1.0], colsample_bytree=[0.2, 0.4, 0.6, 0.8, 1.0])]),
    ('min_child_weight x gamma', [P(**d) for d in grid_product(min_child_weight=[1, 3, 5, 10], gamma=[0, 0.5, 2])]),
    ('L2 / L1 regularisation', [P(**d) for d in grid_product(reg_lambda=[0.1, 1, 5, 20], reg_alpha=[0, 0.5, 2])]),
    ('max_delta_step', [P(max_delta_step=v) for v in [0, 1, 3, 5]]),
    ('class weight again', [P(scale_pos_weight=v) for v in [1, 2, 3.74, 7, NPOS_NEG, 20, 30]]),
]

MLP_STAGES = [
    ('checkpoint rule', [P(ckpt=v) for v in ['val@0.5', 'val_tuned', 'last']]),
    ('class weight / focal loss', [P(**d) for d in grid_product(pos_weight=[1.0, 2, 3.74, 7, NPOS_NEG], loss=['bce', 'focal'])]),
    ('missing values / high-missing columns', [{'mode': m, 'miss_thr': t} for m in ['median', 'mean', 'knn5'] for t in [1.0, 0.5, 0.2, 0.05]]),
    ('scaling / outlier clipping', [{'pre_scale': s, **P(clip=c)} for s in [None, 'robust', 'quantile'] for c in [0, 3, 5]]),
    ('hidden layers', [P(hidden_sizes=h) for h in [(64,), (256,), (128, 64), (256, 128), (512, 256), (128, 64, 32), (256, 128, 64)]]),
    ('dropout x weight decay', [P(**d) for d in grid_product(dropout=[0.0, 0.1, 0.3, 0.5], weight_decay=[1e-4, 1e-3, 1e-2])]),
    ('learning rate x epochs', [P(**d) for d in grid_product(learning_rate=[3e-4, 1e-3, 3e-3], epochs=[30, 60, 120, 200])]),
    ('batch size x LR schedule', [P(**d) for d in grid_product(batch_size=[32, 64, 128], sched=[None, 'cos'])]),
    ('oversampling fails with noise', [P(os_ratio=0.0, os_noise=0.0)] +
     [P(**d) for d in grid_product(os_ratio=[0.25, 0.5, 1.0], os_noise=[0.0, 0.1, 0.3, 0.5])]),
    ('input noise x BatchNorm', [P(**d) for d in grid_product(input_noise=[0.0, 0.05, 0.1, 0.2], norm=[None, 'bn'])]),
    ('class weight again', [P(pos_weight=v) for v in [1.0, 2, 3.74, 7, NPOS_NEG]]),
]


def merge(cfg, patch):
    new = copy.deepcopy(cfg)
    for k, v in patch.items():
        if k == 'params':
            new.setdefault('params', {}).update(v)
        else:
            new[k] = v
    return new


def key(cfg, grid):
    return json.dumps(cfg, sort_keys=True, default=str) + '|' + grid


if __name__ == '__main__':
    family = sys.argv[1]
    n_jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    stages = XGB_STAGES if family == 'XGBoost' else MLP_STAGES
    out = open(f'results/ladder_{family}.jsonl', 'w')
    cache = {}
    par = Parallel(n_jobs=n_jobs, backend='loky')

    def evaluate(cfgs, grid='provided'):
        todo = [c for c in cfgs if key(c, grid) not in cache]
        todo = list({key(c, grid): c for c in todo}.values())
        res = par(delayed(_one)(family, c, s, grid) for c in todo for s in SEEDS)
        for i, c in enumerate(todo):
            rows = res[i * len(SEEDS):(i + 1) * len(SEEDS)]
            f = [r['f1_tuned'] for r in rows]
            cache[key(c, grid)] = {'mean': float(np.mean(f)), 'sd': float(np.std(f)), 'seed42': rows[0]['f1_tuned'],
                                   'thr42': rows[0]['threshold'], 'f1_05_mean': float(np.mean([r['f1_at_0.5'] for r in rows])),
                                   'f1_05_seed42': rows[0]['f1_at_0.5'], 'ap_mean': float(np.mean([r['ap'] for r in rows])),
                                   'epochs': [r['best_epoch'] for r in rows], 'per_seed': f}
        return [cache[key(c, grid)] for c in cfgs]

    def log(stage_i, stage, label, cfg, r, accepted, grid='provided', score_name='f1_tuned'):
        out.write(json.dumps({'family': family, 'stage_i': stage_i, 'stage': stage, 'label': label, 'cfg': cfg,
                              'grid': grid, 'score': score_name, 'accepted': accepted, **r}, default=str) + '\n')
        out.flush()

    t0 = time.time()
    best = {}
    r0 = evaluate([best])[0]
    log(0, 'supplied baseline @0.5', 'supplied', best, {**r0, 'mean': r0['f1_05_mean'], 'seed42': r0['f1_05_seed42']}, True,
        score_name='f1_at_0.5')
    log(1, 'Validation threshold', 'tuned threshold (0.01 grid)', best, r0, True)
    best_r = r0
    print(f'[{time.time() - t0:.0f}s] stage 1 threshold: {r0["mean"]:.4f}', flush=True)
    for si, (stage, patches) in enumerate(stages, start=2):
        cfgs = [merge(best, p) for p in patches]
        rs = evaluate(cfgs)
        j = int(np.argmax([r['mean'] for r in rs]))
        accept = rs[j]['mean'] > best_r['mean'] + 1e-12
        for i, (p, c, r) in enumerate(zip(patches, cfgs, rs)):
            log(si, stage, json.dumps(p, default=str), c, r, bool(accept and i == j))
        if accept:
            best, best_r = cfgs[j], rs[j]
        print(f'[{time.time() - t0:.0f}s] stage {si} {stage}: best variant {rs[j]["mean"]:.4f} '
              f'-> {"KEEP" if accept else "no gain"}; current {best_r["mean"]:.4f} (seed42 {best_r["seed42"]:.4f})', flush=True)
    # last stage: finer threshold grid (0.001) on the final configuration
    rf = evaluate([best], 'fine')[0]
    si = len(stages) + 2
    accept = rf['mean'] > best_r['mean'] + 1e-12
    log(si, 'threshold grid 0.001', 'fine grid', best, rf, accept, grid='fine')
    print(f'[{time.time() - t0:.0f}s] stage {si} fine threshold grid: {rf["mean"]:.4f} -> {"KEEP" if accept else "no gain"}')
    json.dump({'family': family, 'cfg': best, 'grid': 'fine' if accept else 'provided',
               'result': rf if accept else best_r}, open(f'results/ladder_{family}_best.json', 'w'), indent=1, default=str)
