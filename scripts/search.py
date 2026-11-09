"""Optuna search under the official w8 rules: every model is fitted on Train only, the objective is the
Validation Macro-F1 at the Validation-selected threshold, averaged over 3 training seeds (42, 43, 44) so that
the search does not chase one lucky seed. Test rows are never loaded.
usage: python scripts/search.py <XGBoost|MLP> <space: main|same> <study> <n_trials>"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings('ignore')
import optuna
from w8lib import *  # noqa

SEEDS = (42, 43, 44)


def space_xgb(t, same):
    if same:
        p = dict(miss_thr=1.0, scale='standard', impute='median')
    else:
        p = dict(miss_thr=t.suggest_categorical('miss_thr', [0.05, 0.1, 0.2, 0.5, 1.0]))
        im = t.suggest_categorical('impute', ['native', 'median', 'knn5'])
        p['impute'] = im
        if im == 'knn5':
            p['scale'] = 'quantile'
    p.update(
        n_estimators=t.suggest_int('n_estimators', 30, 2000, log=True),
        learning_rate=t.suggest_float('learning_rate', 0.003, 0.3, log=True),
        max_depth=t.suggest_int('max_depth', 1, 8),
        min_child_weight=t.suggest_float('min_child_weight', 0.3, 30, log=True),
        subsample=t.suggest_float('subsample', 0.3, 1.0),
        colsample_bytree=t.suggest_float('colsample_bytree', 0.05, 1.0),
        colsample_bynode=t.suggest_float('colsample_bynode', 0.2, 1.0),
        gamma=t.suggest_float('gamma', 1e-3, 10, log=True),
        reg_lambda=t.suggest_float('reg_lambda', 1e-2, 100, log=True),
        reg_alpha=t.suggest_float('reg_alpha', 1e-3, 10, log=True),
        scale_pos_weight=t.suggest_float('scale_pos_weight', 1, 40, log=True),
        max_delta_step=t.suggest_float('max_delta_step', 0, 10),
    )
    return p


def space_mlp(t, same):
    if same:  # same input + same imbalance tool (class weight only) as the XGBoost 'same' study
        p = dict(miss_thr=1.0, scale='standard', impute='median',
                 pos_weight=t.suggest_float('pos_weight', 1, 40, log=True))
    else:
        p = dict(
            miss_thr=t.suggest_categorical('miss_thr', [0.05, 0.1, 0.2, 0.5, 1.0]),
            scale=t.suggest_categorical('scale', ['standard', 'robust', 'quantile']),
            impute=t.suggest_categorical('impute', ['mean', 'median', 'knn5']),
            clip=t.suggest_categorical('clip', [0, 3, 5]),
            indicator=t.suggest_categorical('indicator', [False, True]),
            pos_weight=t.suggest_float('pos_weight', 1, 40, log=True),
            focal=t.suggest_categorical('focal', [0.0, 1.0, 2.0]),
            os_ratio=t.suggest_categorical('os_ratio', [0.0, 0.25, 0.5, 1.0]),
            os_noise=t.suggest_float('os_noise', 0.0, 0.5),
            noise=t.suggest_float('noise', 0.0, 0.3),
            label_smooth=t.suggest_categorical('label_smooth', [0.0, 0.05, 0.1]),
            in_drop=t.suggest_float('in_drop', 0.0, 0.4),
            norm=t.suggest_categorical('norm', ['none', 'bn', 'ln']),
            act=t.suggest_categorical('act', ['relu', 'gelu', 'silu']),
            sched=t.suggest_categorical('sched', ['cos', 'onecycle', 'none']),
        )
    p.update(
        n_layers=t.suggest_int('n_layers', 1, 4),
        width=t.suggest_int('width', 16, 512, log=True),
        taper=t.suggest_categorical('taper', [1.0, 0.5]),
        dropout=t.suggest_float('dropout', 0.0, 0.6),
        lr=t.suggest_float('lr', 1e-4, 1e-2, log=True),
        wd=t.suggest_float('wd', 1e-6, 1e-1, log=True),
        epochs=t.suggest_int('epochs', 10, 300, log=True),
        batch=t.suggest_categorical('batch', [32, 64, 128, 256]),
        ckpt=t.suggest_categorical('ckpt', ['last', 'best']),
    )
    return p


def evaluate_params(family, p, seeds=SEEDS):
    rows = []
    for s in seeds:
        rows.append({'seed': s, **val_summary(train_any(family, p, s))})
    f1 = [r['val_macro_f1'] for r in rows]
    return float(np.mean(f1)), rows


if __name__ == '__main__':
    family, space, study_name, n_trials = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    same = space == 'same'
    if os.name == 'nt':
        storage = f'sqlite:///results/optuna_{study_name}.db'
    else:
        from optuna.storages import JournalStorage
        from optuna.storages.journal import JournalFileBackend
        storage = JournalStorage(JournalFileBackend(f'results/optuna_{study_name}.log'))
    sampler = optuna.samplers.TPESampler(multivariate=True, group=True, constant_liar=True, n_startup_trials=40,
                                         seed=int(os.environ.get('WORKER', 0)))
    study = optuna.create_study(study_name=study_name, storage=storage, direction='maximize',
                                sampler=sampler, load_if_exists=True)

    def objective(t):
        p = space_xgb(t, same) if family == 'XGBoost' else space_mlp(t, same)
        f1, rows = evaluate_params(family, p)
        t.set_user_attr('params_full', p)
        t.set_user_attr('per_seed', rows)
        t.set_user_attr('f1_sd', float(np.std([r['val_macro_f1'] for r in rows])))
        return f1

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=n_trials, gc_after_trial=True)
