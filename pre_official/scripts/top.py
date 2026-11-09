"""usage: python scripts/top.py <study> [n]  -- print top trials' params"""
import sys, os, json
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
optuna.logging.set_verbosity(optuna.logging.WARNING)
study, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 5
storage = f'sqlite:///results/optuna_{study}.db' if os.path.exists(f'results/optuna_{study}.db') else JournalStorage(JournalFileBackend(f'results/optuna_{study}.log'))
st = optuna.load_study(study_name=study, storage=storage)
ts = sorted([t for t in st.trials if t.value is not None], key=lambda t: -t.value)
print(study, len(ts), 'finished')
for t in ts[:n]:
    a = t.user_attrs
    print(f"#{t.number} f1 {t.value:.4f} f1x {a['f1x']:.4f} auc {a['auc']:.3f} ap {a['ap']:.3f} | {a['params_full']}")
