"""Last step after the manual ladder: Optuna search over the same v2 code, started from the ladder's best setting
(enqueued as trial 0). Objective = mean Validation Macro-F1 over training seeds 42-46 (same score as the ladder).
Train-only fitting, Validation-only selection, Test never loaded.
usage: python scripts/search2.py <XGBoost|MLP> <study> <n_trials>"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings('ignore')
import numpy as np
import optuna
import v2

SEEDS = [42, 43, 44, 45, 46]
HIDDEN = {'h64': (64,), 'h128': (128,), 'h256': (256,), 'h128-64': (128, 64), 'h256-128': (256, 128),
          'h512-256': (512, 256), 'h128-64-32': (128, 64, 32), 'h256-128-64': (256, 128, 64)}
NONE = 'none'


def space(t, family):
    if family == 'XGBoost':
        cfg = {'mode': t.suggest_categorical('mode', ['native', 'median', 'mean', 'knn5']),
               'miss_thr': t.suggest_categorical('miss_thr', [1.0, 0.5, 0.2, 0.1, 0.05])}
        cfg['params'] = dict(
            n_estimators=t.suggest_int('n_estimators', 50, 2000, log=True),
            learning_rate=t.suggest_float('learning_rate', 0.003, 0.3, log=True),
            max_depth=t.suggest_int('max_depth', 1, 8),
            min_child_weight=t.suggest_float('min_child_weight', 0.5, 20, log=True),
            subsample=t.suggest_float('subsample', 0.3, 1.0),
            colsample_bytree=t.suggest_float('colsample_bytree', 0.05, 1.0),
            gamma=t.suggest_float('gamma', 0.0, 5.0),
            reg_lambda=t.suggest_float('reg_lambda', 0.01, 100, log=True),
            reg_alpha=t.suggest_float('reg_alpha', 0.0, 10.0),
            scale_pos_weight=t.suggest_float('scale_pos_weight', 1, 40, log=True),
            max_delta_step=t.suggest_float('max_delta_step', 0, 10))
        return cfg
    ps = t.suggest_categorical('pre_scale', [NONE, 'robust', 'quantile'])
    cfg = {'mode': t.suggest_categorical('mode', ['median', 'mean', 'knn5']),
           'miss_thr': t.suggest_categorical('miss_thr', [1.0, 0.5, 0.2, 0.1, 0.05]),
           'pre_scale': None if ps == NONE else ps}
    loss = t.suggest_categorical('loss', ['bce', 'focal'])
    norm = t.suggest_categorical('norm', [NONE, 'bn'])
    sched = t.suggest_categorical('sched', [NONE, 'cos'])
    cfg['params'] = dict(
        clip=t.suggest_categorical('clip', [0, 3, 5]),
        hidden_sizes=HIDDEN[t.suggest_categorical('hidden', list(HIDDEN))],
        dropout=t.suggest_float('dropout', 0.0, 0.6),
        weight_decay=t.suggest_float('weight_decay', 1e-5, 1e-1, log=True),
        learning_rate=t.suggest_float('learning_rate', 1e-4, 1e-2, log=True),
        epochs=t.suggest_int('epochs', 20, 300, log=True),
        batch_size=t.suggest_categorical('batch_size', [32, 64, 128, 256]),
        sched=None if sched == NONE else sched,
        norm=None if norm == NONE else norm,
        loss=loss, focal_gamma=t.suggest_categorical('focal_gamma', [1.0, 2.0]),
        pos_weight=t.suggest_float('pos_weight', 1.0, 20.0, log=True),
        os_ratio=t.suggest_categorical('os_ratio', [0.0, 0.25, 0.5, 1.0]),
        os_noise=t.suggest_float('os_noise', 0.0, 0.5),
        input_noise=t.suggest_float('input_noise', 0.0, 0.3),
        ckpt=t.suggest_categorical('ckpt', ['val@0.5', 'val_tuned', 'last']))
    return cfg


def to_trial_params(family, cfg):
    """ladder best cfg -> Optuna param dict (for enqueue_trial)."""
    base = dict(v2.BASE_PARAMS) if family == 'XGBoost' else {**v2.MLP_BASE_PARAMS, **v2.MLP_V2_EXTRA}
    p = {**base, **cfg.get('params', {})}
    if family == 'XGBoost':
        keys = ['n_estimators', 'learning_rate', 'max_depth', 'min_child_weight', 'subsample', 'colsample_bytree',
                'gamma', 'reg_lambda', 'reg_alpha', 'scale_pos_weight', 'max_delta_step']
        d = {k: p.get(k, 0.0) for k in keys}
        d.update(mode=cfg.get('mode', 'native'), miss_thr=cfg.get('miss_thr', 1.0))
        d['max_delta_step'] = p.get('max_delta_step', 0.0)
        return d
    hs = tuple(p['hidden_sizes'])
    d = {k: p[k] for k in ['clip', 'dropout', 'weight_decay', 'learning_rate', 'epochs', 'batch_size', 'loss', 'focal_gamma',
                           'pos_weight', 'os_ratio', 'os_noise', 'input_noise', 'ckpt']}
    d.update(hidden=[k for k, v in HIDDEN.items() if v == hs][0], sched=p['sched'] or NONE, norm=p['norm'] or NONE,
             mode=cfg.get('mode', 'median'), miss_thr=cfg.get('miss_thr', 1.0), pre_scale=cfg.get('pre_scale') or NONE)
    return d


if __name__ == '__main__':
    family, study_name, n_trials = sys.argv[1], sys.argv[2], int(sys.argv[3])
    from optuna.storages import JournalStorage
    from optuna.storages.journal import JournalFileBackend
    storage = JournalStorage(JournalFileBackend(f'results/optuna_{study_name}.log'))
    worker = int(os.environ.get('WORKER', 0))
    sampler = optuna.samplers.TPESampler(multivariate=True, group=True, constant_liar=True, n_startup_trials=30, seed=worker)
    study = optuna.create_study(study_name=study_name, storage=storage, direction='maximize', sampler=sampler,
                                load_if_exists=True)
    if worker == 0 and len(study.trials) == 0:
        best = json.load(open(f'results/ladder_{family}_best.json'))
        study.enqueue_trial(to_trial_params(family, best['cfg']), user_attrs={'source': 'ladder best'})

    def objective(t):
        cfg = space(t, family)
        rows = [v2.run_config(family, cfg, s)[1] for s in SEEDS]
        f = [r['f1_tuned'] for r in rows]
        t.set_user_attr('cfg', json.loads(json.dumps(cfg, default=str)))
        t.set_user_attr('per_seed', f)
        t.set_user_attr('seed42', f[0])
        t.set_user_attr('sd', float(np.std(f)))
        return float(np.mean(f))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)
