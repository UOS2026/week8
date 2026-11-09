import sys; sys.path.insert(0, 'scripts')
from evaluate import cv, log

if __name__ == '__main__':
    runs = [
        ('xgb_default_raw', 'xgb', {}),
        ('xgb_default_raw_spw13', 'xgb', {'scale_pos_weight': 13.0}),
        ('logreg_median_C0.01', 'logreg', {'impute': 'median', 'C': 0.01}),
        ('mlp_default_median', 'mlp', {'impute': 'median', 'n_layers': 2, 'width': 128, 'epochs': 100, 'lr': 1e-3}),
        ('mlp_default_median_pw13', 'mlp', {'impute': 'median', 'n_layers': 2, 'width': 128, 'epochs': 100, 'lr': 1e-3, 'pos_weight': 13.0}),
    ]
    for name, kind, p in runs:
        log(name, kind, p, cv(kind, p))
