"""Shared data / split / metric code for the SECOM MLP vs XGBoost study.
Split: stratified 70/10/20 (train/val/test), SPLIT_SEED 42 (provisional until the official w8 notebook)."""
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, RepeatedStratifiedKFold
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SEED = 42

def load():
    X = pd.read_csv(ROOT / 'data/secom/secom.data', sep=' ', header=None).values.astype(np.float64)
    lab = pd.read_csv(ROOT / 'data/secom/secom_labels.data', sep=' ', header=None)
    y = (lab[0].values == 1).astype(np.int64)  # 1 = fail (minority)
    return X, y

def split(X, y, seed=SPLIT_SEED):
    idx = np.arange(len(y))
    i_trv, i_te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    i_tr, i_va = train_test_split(i_trv, test_size=0.125, stratify=y[i_trv], random_state=seed)  # 0.125*0.8 = 0.10
    return i_tr, i_va, i_te

def macro_f1(y, p):
    return f1_score(y, p, average='macro', zero_division=0)

def best_threshold(y, s, grid=None):
    """threshold on score s maximising macro F1 (ties -> median of best thresholds)."""
    if grid is None:
        grid = np.unique(np.quantile(s, np.linspace(0.5, 0.995, 200)))
    f = np.array([macro_f1(y, (s >= t).astype(int)) for t in grid])
    best = np.flatnonzero(f >= f.max() - 1e-12)
    return float(grid[best[len(best) // 2]]), float(f.max())

def cv_splits(y, n_splits=5, n_repeats=3, seed=0):
    return list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed).split(np.zeros(len(y)), y))
