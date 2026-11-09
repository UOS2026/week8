# SECOM Fault Classification: XGBoost vs. MLP

AI Lab Week 8 experiments on semiconductor fault classification using the SECOM dataset. Both XGBoost and a PyTorch multilayer perceptron (MLP) were trained and compared. Model configurations, checkpoints, and decision thresholds were selected using **Validation Macro-F1**.

**[Open the final executed notebook and Results Report](results/AILAB_w8_v5_final.ipynb).** It includes the experiment comparisons, Validation analysis, final Test evaluation, confusion matrices, and discussion of the generalization gap.

## Repository structure

```text
results/
  AILAB_w8_v1.ipynb          # Executed experiments and version-specific reports
  AILAB_w8_v2.ipynb
  AILAB_w8_v3.ipynb
  AILAB_w8_v4.ipynb
  AILAB_w8_v5.ipynb          # Final Validation experiments
  AILAB_w8_v5_final.ipynb    # Final Test results and completed Results Report
scripts/
  AILAB_w8.ipynb             # Original assignment notebook
  AILAB_w8_v1.ipynb          # Unexecuted experiment implementations
  AILAB_w8_v2.ipynb
  AILAB_w8_v3.ipynb
  AILAB_w8_v4.ipynb
  AILAB_w8_v5.ipynb
```

## Dataset and evaluation protocol

- **Dataset:** [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), with 1,567 samples and 590 sensor columns in the loaded matrix. Timestamps are excluded from the features.
- **Labels:** original `-1` maps to Pass (`0`); original `+1` maps to Fail (`1`). Fail is the positive class.
- **Fixed stratified split:** approximately 70% Train, 10% Validation, and 20% Test, using split seed `42`.
- **Primary metric:** Macro-F1. Supplementary metrics are Accuracy, Balanced Accuracy, Fail Precision/Recall/F1, and Average Precision (AP).

| Split | Pass | Fail | Total |
|:--|--:|--:|--:|
| Train | 1,023 | 73 | 1,096 |
| Validation | 147 | 10 | 157 |
| Test | 293 | 21 | 314 |

Preprocessing and model parameters are fitted on Train only. Validation selects hyperparameters, checkpoints, thresholds, and the final model family. Train and Validation are never combined for refitting. Predictions use `score >= threshold`.

The supplied final Test evaluation cell is preserved. Test results are used for final reporting, and the selected model and threshold are retained after evaluation. The final predictor is one MLP; XGBoost and MLP predictions are not ensembled.

## Experiments

The final version compares **93 candidates**: two original baselines, 29 additional XGBoost candidates, and 62 additional MLP candidates. An all-Pass predictor is reported separately.

| Version | Main additions |
|:--|:--|
| v1 | Class weighting, missing-value handling, regularization, feature selection, and threshold tuning |
| v2 | Local hyperparameter comparisons, balanced Train sampling, and PCA |
| v3 | XGBoost checkpoint selection; MLP batch size, input noise, focal loss, and soft Macro-F1 loss |
| v4 | MLP weight decay, learning rate, dropout, normalization, activation, and longer training |
| v5 | MLP width/depth, positive-class weights, quantile transformation, PCA/whitening, and correlation filtering |

In v5, candidate-level Macro-F1 ties are resolved by higher Validation AP, followed by declaration order. Epoch ties retain the earlier checkpoint. The full experiment tables and analysis are saved in the executed notebooks.

### Validation comparison across versions

The following values come from each archived executed notebook. Each family is evaluated at its own Validation-selected threshold. Later versions retain the earlier candidates, so candidate counts are cumulative. All versions use the same fixed split.

| Version | Candidates | Best XGBoost Macro-F1 | Best MLP Macro-F1 | Selected family | Selected Macro-F1 | Change from previous version |
|:--|--:|--:|--:|:--|--:|--:|
| [v1](results/AILAB_w8_v1.ipynb) | 21 | 0.720143 | 0.719324 | XGBoost | 0.720143 | — |
| [v2](results/AILAB_w8_v2.ipynb) | 45 | 0.720143 | 0.720143 | XGBoost | 0.720143 | +0.000000 |
| [v3](results/AILAB_w8_v3.ipynb) | 61 | 0.720143 | 0.736577 | MLP | 0.736577 | +0.016435 |
| [v4](results/AILAB_w8_v4.ipynb) | 73 | 0.720143 | 0.736577 | MLP | 0.736577 | +0.000000 |
| [v5](results/AILAB_w8_v5.ipynb) | 93 | 0.720143 | **0.754961** | **MLP** | **0.754961** | **+0.018384** |

Changes are calculated from the unrounded saved scores. The selected models were `XGB_deeper_reg` in v1/v2, `V3_MLP_decay0003` in v3/v4, and `V5_MLP_wd6em3_wide` in v5. The selected Macro-F1 increased by approximately **0.034818** from v1 to v5, while the best XGBoost score remained unchanged.

#### Error trade-offs of the selected models

| Version | False positives | False negatives | Fail Precision | Fail Recall | Fail F1 | AP | Threshold |
|:--|--:|--:|--:|--:|--:|--:|--:|
| v1 | 3 | 6 | 0.571429 | 0.400000 | 0.470588 | 0.259660 | 0.261219 |
| v2 | 3 | 6 | 0.571429 | 0.400000 | 0.470588 | 0.259660 | 0.261219 |
| v3 | 2 | 6 | 0.666667 | 0.400000 | 0.500000 | 0.384419 | 0.693931 |
| v4 | 2 | 6 | 0.666667 | 0.400000 | 0.500000 | 0.384419 | 0.693931 |
| v5 | **1** | 6 | **0.800000** | 0.400000 | **0.533333** | **0.443176** | 0.936356 |

- **v1 to v2:** the MLP caught up with XGBoost, but the overall best Macro-F1 did not increase. The original declaration-order tie-break retained XGBoost.
- **v2 to v3:** the MLP with weight decay `0.003` reduced false positives from three to two while detecting four failures, raising Macro-F1 to `0.736577`.
- **v3 to v4:** additional local tuning did not improve the highest Macro-F1. The new weight-decay `0.006` model tied that score and had higher AP (`0.400684`), but the historical declaration-order rule retained the earlier model. The table reports that actual selection.
- **v4 to v5:** widening the MLP to `(256, 128)` with weight decay `0.006` reduced false positives to one and increased AP to `0.443176`, producing the highest Validation Macro-F1.

Across the selected models, **Fail Recall stayed at 0.4**: four of ten Validation failures were detected. The Macro-F1 gains therefore came from fewer false alarms rather than increased failure detection. The thresholds are model-specific and must remain paired with their fitted weights and preprocessing.

These are Validation selection results, not proof of improved generalization. Repeated candidate, checkpoint, and threshold comparisons on only ten Validation failures can favor configurations that do not transfer to Test; the final Test results below show this limitation.

## Selected final model

**Experiment:** `V5_MLP_wd6em3_wide`

| Setting | Value |
|:--|:--|
| Preprocessing | Train-based constant/all-missing feature removal, median imputation, and StandardScaler |
| Input | 468 retained sensors |
| Architecture | `468 -> 256 -> 128 -> 1`, ReLU, dropout `0.3` |
| Loss | Weighted `BCEWithLogitsLoss`, `pos_weight = 1023 / 73` |
| Optimizer | AdamW, learning rate `0.001`, weight decay `0.006` |
| Batch size | `64` |
| Training budget | `60` epochs; selected checkpoint at epoch **47** |
| Training seed | `42` |
| Frozen decision threshold | **`0.9363560080528259`** |

## Final results

| Metric | Validation | Test |
|:--|--:|--:|
| **Macro-F1** | **0.754961** | **0.511945** |
| Accuracy | 0.955414 | 0.914013 |
| Balanced Accuracy | 0.696599 | 0.511864 |
| Fail Precision | 0.800000 | 0.125000 |
| Fail Recall | 0.400000 | 0.047619 |
| Fail F1 | 0.533333 | 0.068966 |
| Average Precision | 0.443176 | 0.1274 |

Test AP is shown at the precision available in the saved output.

### Test confusion matrix

| Actual / Predicted | Pass | Fail |
|:--|--:|--:|
| Pass | 286 | 7 |
| Fail | 20 | 1 |

The model detected **1 of 21 Test failures**. Macro-F1 decreased by approximately **0.243016** from Validation to Test, indicating weak generalization despite an Accuracy of approximately 91.4%. The small Validation set, extensive configuration/checkpoint/threshold selection, and model overfitting are possible contributors; this experiment does not isolate their causal effects.

The notebook also reports the frozen model at threshold `0.5` and the other comparison models. These are diagnostic rows: the final result remains the preselected MLP at its frozen Validation threshold. No model replacement or threshold adjustment was made after inspecting Test results.

## Inspecting and reproducing the work

1. Open a notebook in `results/` to inspect saved outputs without rerunning it.
2. For Validation-only reproduction, open `scripts/AILAB_w8_v5.ipynb` in Jupyter or Google Colab and run the setup, data, training, and Validation sections in order. The data loader downloads SECOM if the raw files are absent.
3. Use the recorded environment when comparing results. The install cell specifies compatible version ranges; different library versions can change training trajectories and selected checkpoints.

The recorded final run used Python `3.12.8`, NumPy `2.2.2`, pandas `2.3.3`, scikit-learn `1.9.1`, XGBoost `3.4.1`, and PyTorch `2.6.0+cu124`. Training ran on **CPU**, with two PyTorch threads and deterministic algorithms enabled.

The final Test evaluation is already recorded in `results/AILAB_w8_v5_final.ipynb`. Do not use the held-out Test scores to continue model or threshold selection.

Execution generates experiment CSVs, environment information, a Validation model bundle, `SECOM_final_model.joblib`, and `SECOM_final_test_results.csv` in the notebook's working directory. These verification artifacts are not included in this repository. The final notebook contains the saved results and report.
