import sys, time; sys.path.insert(0, 'scripts')
import warnings; warnings.filterwarnings('ignore')
from w8lib import *
t = time.time()
b = train_candidate("native", {"scale_pos_weight": 1.0})
m = train_mlp("median", {"pos_weight": 1.0})
for c in (b, m):
    print(c['family'], 'baseline @0.5', round(evaluate_scores(y_val, c['val_prob'])[MAIN_METRIC], 4), val_summary(c))
    thr_o, _ = select_threshold(y_val, c['val_prob'], np.linspace(0.01, 0.99, 99))
    print('  official grid thr', thr_o, round(evaluate_scores(y_val, c['val_prob'], thr_o)[MAIN_METRIC], 4))
print('baselines', time.time() - t)
t = time.time()
cx = train_xgb(dict(scale_pos_weight=10, n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5))
cm = train_mlp_custom(dict(miss_thr=0.5, scale='standard', impute='median', epochs=60, os_ratio=1.0, os_noise=0.2, ckpt='last'))
cm2 = train_mlp_custom(dict(miss_thr=0.05, scale='quantile', impute='knn5', clip=3, epochs=60, pos_weight=5, ckpt='best'))
for c in (cx, cm, cm2):
    s = val_summary(c)
    thr_o, _ = select_threshold(y_val, c['val_prob'], THRESHOLD_GRID)
    print(c['family'], s, 'official-rule thr', thr_o, evaluate_scores(y_val, c['val_prob'], thr_o)[MAIN_METRIC], c.get('best_epoch'))
    # predict_candidate must reproduce val_prob through the supplied helper
    print('  predict_candidate == val_prob:', np.allclose(predict_candidate(c, X_val), c['val_prob']))
print('custom', time.time() - t)
