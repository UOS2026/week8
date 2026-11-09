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
