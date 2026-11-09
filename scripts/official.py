"""Verbatim copy of the PROVIDED code in AILAB_w8.ipynb (data loader, fixed split, metrics,
preprocessing helpers, XGBoost/MLP baselines, predict_candidate, select_threshold).
Only the data path differs (DATA_ROOT) and display/plot lines are removed.
Test rows are never touched here (X_test / y_test are not created)."""
from pathlib import Path
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, average_precision_score)
from xgboost import XGBClassifier

SPLIT_SEED = 42  # FIXED
TRAIN_SEED = 42
DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "secom"

X = pd.read_csv(DATA_ROOT / "secom.data", sep=r"\s+", header=None)
raw_labels = pd.read_csv(DATA_ROOT / "secom_labels.data", sep=r"\s+", header=None)
assert len(X) == len(raw_labels) == 1567
assert set(raw_labels[0].unique()) == {-1, 1}
y = raw_labels[0].map({-1: 0, 1: 1}).astype(int)
X.columns = [f"sensor_{i:03d}" for i in range(X.shape[1])]

# FIXED SPLIT — DO NOT MODIFY
all_idx = np.arange(len(y))
trainval_idx, test_idx = train_test_split(
    all_idx, test_size=0.20, stratify=y, random_state=SPLIT_SEED)
train_idx, val_idx = train_test_split(
    trainval_idx, test_size=0.125, stratify=y.iloc[trainval_idx], random_state=SPLIT_SEED)
X_train, y_train = X.iloc[train_idx].copy(), y.iloc[train_idx].copy()
X_val, y_val = X.iloc[val_idx].copy(), y.iloc[val_idx].copy()

# PROVIDED METRICS — DO NOT CHANGE
MAIN_METRIC = "Macro-F1"
def evaluate_scores(y_true, probabilities, threshold=0.5):
    probabilities = np.asarray(probabilities)
    assert probabilities.shape == (len(y_true),)
    assert np.isfinite(probabilities).all()
    predictions = (probabilities >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Macro-F1": f1_score(y_true, predictions, labels=[0, 1], average="macro", zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y_true, predictions),
        "Fail Precision": precision_score(y_true, predictions, zero_division=0),
        "Fail Recall": recall_score(y_true, predictions, zero_division=0),
        "Fail F1": f1_score(y_true, predictions, zero_division=0),
        "AP": average_precision_score(y_true, probabilities),
    }

def fit_preprocessor(X_fit, mode):
    if mode not in {"native", "mean", "median"}:
        raise ValueError("mode must be native, mean, or median")
    columns = X_fit.columns[X_fit.nunique(dropna=True) > 1].tolist()
    assert columns, "No usable training features."
    imputer = None
    if mode != "native":
        imputer = SimpleImputer(strategy=mode)
        imputer.fit(X_fit[columns])
    return {"mode": mode, "columns": columns, "imputer": imputer}

def transform_features(X_input, preprocessing):
    values = X_input[preprocessing["columns"]]
    if preprocessing["imputer"] is not None:
        values = preprocessing["imputer"].transform(values)
    return np.asarray(values, dtype=np.float32)

BASE_PARAMS = dict(
    objective="binary:logistic", booster="gbtree", tree_method="hist",
    eval_metric="logloss", n_estimators=150, learning_rate=0.05,
    max_depth=3, min_child_weight=1, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.0, reg_lambda=1.0, scale_pos_weight=1.0,
    random_state=TRAIN_SEED, n_jobs=2,
)

def train_candidate(mode, overrides):
    preprocessing = fit_preprocessor(X_train, mode)
    params = {**BASE_PARAMS, **overrides}
    model = XGBClassifier(**params)
    model.fit(transform_features(X_train, preprocessing), y_train)
    val_prob = model.predict_proba(transform_features(X_val, preprocessing))[:, 1]
    return {"model": model, "preprocessing": preprocessing, "params": params,
            "mode": mode, "val_prob": val_prob, "family": "XGBoost"}

MLP_BASE_PARAMS = dict(hidden_sizes=(128, 64), dropout=0.3, epochs=60,
    batch_size=64, learning_rate=1e-3, weight_decay=1e-4,
    pos_weight=1.0, seed=TRAIN_SEED, loss="bce", focal_gamma=2.0)

def make_mlp(input_dim, params):
    layers = []
    for width in params["hidden_sizes"]:
        layers += [nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(params["dropout"])]
        input_dim = width
    return nn.Sequential(*layers, nn.Linear(input_dim, 1))

def mlp_loss(logits, targets, params):
    if params["loss"] == "bce":
        return nn.functional.binary_cross_entropy_with_logits(logits, targets,
            pos_weight=logits.new_tensor(params["pos_weight"]))
    if params["loss"] == "focal":
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        prob = torch.sigmoid(logits)
        pt = torch.where(targets == 1, prob, 1 - prob)
        weights = torch.where(targets == 1, params["pos_weight"], 1.0)
        return (weights * (1 - pt).pow(params["focal_gamma"]) * bce).mean()
    raise ValueError("Implement your custom loss here or use bce/focal.")

def train_mlp(mode="median", overrides=None):
    params = {**MLP_BASE_PARAMS, **(overrides or {})}
    torch.manual_seed(params["seed"])
    torch.set_num_threads(2)
    preprocessing = fit_preprocessor(X_train, mode)
    assert mode in {"mean", "median"}, "MLP requires finite inputs; impute first."
    train_array = transform_features(X_train, preprocessing)
    val_array = transform_features(X_val, preprocessing)
    scaler = StandardScaler().fit(train_array)
    preprocessing["scaler"] = scaler
    tx = torch.tensor(scaler.transform(train_array), dtype=torch.float32)
    vx = torch.tensor(scaler.transform(val_array), dtype=torch.float32)
    ty = torch.tensor(y_train.to_numpy(), dtype=torch.float32)
    assert torch.isfinite(tx).all() and torch.isfinite(vx).all()
    loader = DataLoader(TensorDataset(tx, ty), batch_size=params["batch_size"], shuffle=True,
        generator=torch.Generator().manual_seed(params["seed"]))
    model = make_mlp(tx.shape[1], params)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"],
                                 weight_decay=params["weight_decay"])
    history, best_score, best_state, best_epoch = [], -1.0, None, None
    for epoch in range(params["epochs"]):
        model.train()
        total_loss = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = mlp_loss(model(xb).squeeze(1), yb, params)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
        model.eval()
        with torch.no_grad():
            val_prob = torch.sigmoid(model(vx).squeeze(1)).numpy()
        score = evaluate_scores(y_val, val_prob)[MAIN_METRIC]
        history.append({"Epoch": epoch + 1, "Train loss": total_loss / len(ty),
                        "Validation Macro-F1 @0.5": score})
        if score > best_score:
            best_score, best_epoch = score, epoch + 1
            best_state = copy.deepcopy(model.state_dict())
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        val_prob = torch.sigmoid(model(vx).squeeze(1)).numpy()
    return {"model": model, "preprocessing": preprocessing, "params": params,
            "mode": mode, "family": "MLP", "val_prob": val_prob,
            "history": history, "best_epoch": best_epoch}

def predict_candidate(candidate, X_input):
    values = transform_features(X_input, candidate["preprocessing"])
    if candidate["family"] == "XGBoost":
        return candidate["model"].predict_proba(values)[:, 1]
    values = candidate["preprocessing"]["scaler"].transform(values)
    candidate["model"].eval()
    with torch.no_grad():
        return torch.sigmoid(candidate["model"](
            torch.tensor(values, dtype=torch.float32)).squeeze(1)).cpu().numpy()

# from the EDITABLE experiment cell (threshold selection rule kept as supplied)
def select_threshold(y_true, probabilities, thresholds):
    rows = [{"Threshold": float(t), **evaluate_scores(y_true, probabilities, t)}
            for t in thresholds]
    table = pd.DataFrame(rows)
    ranked = table.assign(distance_to_half=(table["Threshold"] - 0.5).abs()).sort_values(
        [MAIN_METRIC, "distance_to_half", "Threshold"], ascending=[False, True, True])
    return float(ranked.iloc[0]["Threshold"]), table
