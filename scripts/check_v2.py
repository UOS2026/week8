import sys, time; sys.path.insert(0, 'scripts')
import warnings; warnings.filterwarnings('ignore')
from v2 import *
a = train_candidate("native", {"scale_pos_weight": 1.0}); b = train_candidate_v2()
print('XGB identical:', np.array_equal(a['val_prob'], b['val_prob']))
a = train_mlp("median", {"pos_weight": 1.0}); b = train_mlp_v2()
print('MLP identical:', np.array_equal(a['val_prob'], b['val_prob']), a['best_epoch'], b['best_epoch'])
t = time.time()
for cfg in [{'params': {'os_ratio': 1.0, 'os_noise': 0.3, 'ckpt': 'val_tuned'}},
            {'mode': 'knn5', 'miss_thr': 0.05, 'pre_scale': 'quantile', 'params': {'clip': 3, 'norm': 'bn', 'sched': 'cos', 'input_noise': 0.1}}]:
    c, s = run_config('MLP', cfg); print(s, np.allclose(predict_candidate(c, X_val), c['val_prob']))
c, s = run_config('XGBoost', {'mode': 'knn5', 'miss_thr': 0.05, 'params': {'scale_pos_weight': 7}}); print(s, np.allclose(predict_candidate(c, X_val), c['val_prob']))
print(time.time() - t)
