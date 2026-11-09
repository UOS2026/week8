"""Optuna search on train+val CV (5-fold x R repeats, cv_seed 0). Test split is never used.
usage: python scripts/tune.py <xgb|mlp> <study_name> <n_trials> [n_jobs]"""
import sys, os, json
sys.path.insert(0, 'scripts')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
import evaluate
from evaluate import cv

kind, study_name, n_trials = sys.argv[1], sys.argv[2], int(sys.argv[3])
n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 8
REPEATS = int(os.environ.get('REPEATS', 4))
evaluate._par = evaluate.Parallel(n_jobs=n_jobs, backend='loky')


def space_xgb(t):
    p = dict(
        n_estimators=t.suggest_int('n_estimators', 50, 1500, log=True),
        learning_rate=t.suggest_float('learning_rate', 0.005, 0.3, log=True),
        max_depth=t.suggest_int('max_depth', 1, 8),
        min_child_weight=t.suggest_float('min_child_weight', 0.5, 30, log=True),
        subsample=t.suggest_float('subsample', 0.4, 1.0),
        colsample_bytree=t.suggest_float('colsample_bytree', 0.05, 1.0),
        gamma=t.suggest_float('gamma', 1e-3, 5, log=True),
        reg_lambda=t.suggest_float('reg_lambda', 1e-2, 100, log=True),
        reg_alpha=t.suggest_float('reg_alpha', 1e-3, 10, log=True),
        scale_pos_weight=t.suggest_float('scale_pos_weight', 1, 30, log=True),
        max_delta_step=t.suggest_float('max_delta_step', 0, 10),
    )
    sel = t.suggest_categorical('select', ['none', 'xgb'])
    if sel != 'none':
        p['select'] = sel; p['k'] = t.suggest_int('k', 10, 300, log=True)
    return p


def space_mlp(t):
    p = dict(
        miss_thr=t.suggest_categorical('miss_thr', [0.05, 0.2, 0.5, 1.0]),
        scale=t.suggest_categorical('scale', ['standard', 'robust', 'quantile']),
        impute=t.suggest_categorical('impute', ['mean', 'median', 'knn5']),
        clip=t.suggest_categorical('clip', [0, 3, 5, 10]),
        select=t.suggest_categorical('select', ['none', 'f', 'mi', 'l1', 'xgb', 'pca']),
        n_layers=t.suggest_int('n_layers', 1, 3),
        width=t.suggest_int('width', 16, 512, log=True),
        taper=t.suggest_categorical('taper', [1.0, 0.5]),
        dropout=t.suggest_float('dropout', 0.0, 0.6),
        in_drop=t.suggest_float('in_drop', 0.0, 0.4),
        norm=t.suggest_categorical('norm', ['none', 'bn', 'ln']),
        act=t.suggest_categorical('act', ['relu', 'gelu', 'silu']),
        lr=t.suggest_float('lr', 1e-4, 1e-2, log=True),
        wd=t.suggest_float('wd', 1e-6, 1e-1, log=True),
        epochs=t.suggest_int('epochs', 10, 300, log=True),
        batch=t.suggest_categorical('batch', [32, 64, 128, 256]),
        pos_weight=t.suggest_float('pos_weight', 1, 20, log=True),
        focal=t.suggest_categorical('focal', [0.0, 1.0, 2.0]),
        os_ratio=t.suggest_categorical('os_ratio', [0.0, 0.25, 0.5, 1.0]),
        noise=t.suggest_float('noise', 0.0, 0.5),
        smote=t.suggest_categorical('smote', [0.0, 0.3, 0.6]),
    )
    if p['select'] != 'none':
        p['k'] = t.suggest_int('k', 5, 300, log=True)
    if p['os_ratio'] > 0:
        p['os_noise'] = t.suggest_float('os_noise', 0.0, 0.5)
    it = t.suggest_categorical('ind_thr', ['none', '0.05', '0.2'])
    if it != 'none':
        p['ind_thr'] = float(it)
    return p


FIXED = json.loads(os.environ['FIXED_PREP']) if os.environ.get('FIXED_PREP') else None
PREP_KEYS = ['miss_thr', 'scale', 'impute', 'clip', 'select', 'k', 'ind_thr']


def space_fixed(t):
    """same-condition mode: identical preprocessed input for both models and the same imbalance handling
    (class-weighted loss only, weight tuned in [1, 30]); only model hyper-parameters are searched."""
    if kind == 'xgb':
        p = space_xgb(t)
        p.pop('select', None); p.pop('k', None)
        p['prep'] = FIXED
        return p
    p = dict(
        n_layers=t.suggest_int('n_layers', 1, 3),
        width=t.suggest_int('width', 16, 512, log=True),
        taper=t.suggest_categorical('taper', [1.0, 0.5]),
        dropout=t.suggest_float('dropout', 0.0, 0.6),
        in_drop=t.suggest_float('in_drop', 0.0, 0.4),
        norm=t.suggest_categorical('norm', ['none', 'bn', 'ln']),
        act=t.suggest_categorical('act', ['relu', 'gelu', 'silu']),
        lr=t.suggest_float('lr', 1e-4, 1e-2, log=True),
        wd=t.suggest_float('wd', 1e-6, 1e-1, log=True),
        epochs=t.suggest_int('epochs', 10, 300, log=True),
        batch=t.suggest_categorical('batch', [32, 64, 128, 256]),
        noise=t.suggest_float('noise', 0.0, 0.5),
        pos_weight=t.suggest_float('scale_pos_weight', 1, 30, log=True),
    )
    p.update(FIXED)
    return p


def objective(t):
    p = space_fixed(t) if FIXED is not None else (space_xgb if kind == 'xgb' else space_mlp)(t)
    r = cv(kind, p, n_repeats=REPEATS, cv_seed=0)
    for k, v in r.items():
        t.set_user_attr(k, v)
    t.set_user_attr('params_full', json.dumps(p))
    return r['f1']


if __name__ == '__main__':
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    worker = int(os.environ.get('WORKER', 0))
    if os.name == 'nt':
        storage = f'sqlite:///results/optuna_{study_name}.db'
    else:  # several workers share one journal file (UBAI)
        storage = JournalStorage(JournalFileBackend(f'results/optuna_{study_name}.log'))
    st = optuna.create_study(study_name=study_name, storage=storage, direction='maximize', load_if_exists=True,
                             sampler=optuna.samplers.TPESampler(seed=worker, multivariate=True, group=True, n_startup_trials=40,
                                                                constant_liar=True))

    def cb(study, t):
        if t.value is not None:
            print(f"#{t.number:4d} f1 {t.value:.4f} auc {t.user_attrs['auc']:.3f} ap {t.user_attrs['ap']:.3f} "
                  f"({t.user_attrs['sec']}s) best #{study.best_trial.number} {study.best_value:.4f}", flush=True)
    st.optimize(objective, n_trials=n_trials, callbacks=[cb], catch=(Exception,))
