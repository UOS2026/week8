# Week 8 — SECOM 반도체 불량 예측: MLP vs XGBoost

> 상태 (2026-11-06): 8주차 공식 노트북이 아직 없어서 UCI 공개 SECOM 데이터와 수업 채팅의 조건(70/10/20, macro F1)으로 먼저 실험했습니다.
> `week8/AILAB_w7_v2.ipynb`는 7주차 노트북과 md5가 같은 사본입니다. 공식 노트북이 나오면 split과 고정 셀을 거기에 맞춰 옮겨야 합니다.
> **Test는 아직 한 번도 돌리지 않았습니다.** 아래 숫자는 모두 train+val 안에서 나온 CV/val 결과입니다.

## TL;DR

| 모델 | 정직한 추정: nested CV macro F1 (외부 20 fold) | 불량 F1 | AUC | 고정 val macro F1 (불량 10개) |
|---|---|---|---|---|
| 로지스틱 회귀 (참고) | 0.551 ± 0.045 | 0.173 | 0.671 | – |
| MLP 기본값 | 0.570 ± 0.035 | 0.202 | 0.671 | – |
| XGBoost 기본값 | 0.570 ± 0.040 | 0.199 | 0.702 | – |
| **MLP 최종** | **0.602 ± 0.047** | 0.257 | 0.716 | 0.646 |
| **XGBoost 최종** | **0.613 ± 0.046** | 0.282 | 0.727 | 0.658 |

- **같은 조건에서 비교하면 MLP와 XGBoost의 차이는 통계적으로 유의하지 않습니다.** 최종 모델끼리 +0.011 (paired t p=0.39, Wilcoxon p=0.52), 같은 전처리(P1)에서 +0.002~0.011 (p≥0.49), 기본값끼리 +0.001 (p=0.97)입니다.
  XGB가 평균은 조금 높고 AUC는 꾸준히 높았습니다(0.71–0.74 vs 0.69–0.72).
- 튜닝 효과는 두 모델 모두 뚜렷했습니다(기본값 대비 MLP +0.032, XGB +0.043, paired t p<0.015).
- 성능에 가장 크게 영향을 준 요소는 ① threshold 튜닝, ② 불균형 처리(MLP는 **노이즈를 섞은 오버샘플링 = 가상 데이터**가 최고), ③ 결측이 많은 열 제거였습니다.
  결측 대체 방법(평균, 중앙값, 0, KNN, MICE, DAE)은 차이가 없었고, SMOTE와 특징 선택은 오히려 손해였습니다.
- 천장은 정직하게 macro F1 약 0.60–0.61(불량 F1 약 0.26–0.28)입니다. 최근 논문(NHSJS 2026)의 최고 불량 F1이 0.22(95% CI 0.15–0.29)라서 이미 그 수준입니다.

## 1. 데이터와 분할

- UCI SECOM: 1,567 칩 × 590 특징, 불량 104 (6.6%). 전체 셀의 4.5%가 결측이고 **모든 행에 결측이 있습니다.** 결측 50% 초과 열 28개, 상수 열 116개.
- 분할: stratified 70/10/20, seed 42 → train 1,096 (불량 73) / val 157 (10) / test 314 (21). 코드는 `scripts/common.py`에 있습니다.
- 평가 지표: macro F1 = (정상 F1 + 불량 F1) / 2. 모든 칩을 정상으로 찍으면 정확도는 93%지만 macro F1은 0.48입니다.

## 2. 평가 프로토콜 (test 보호)

val에 불량이 10개뿐이라, 칩 하나를 맞히고 틀리는 것만으로 불량 F1이 ±0.1 흔들립니다. 그래서 모든 선택을 **train+val(1,253칩, 불량 83) 안의 반복 CV**로 했습니다.

1. **Optuna TPE 탐색**: 5-fold × 4 반복 (cv_seed 0). OOF 예측에서 macro F1이 최대가 되는 threshold를 고르고, 그 F1을 목표값으로 씁니다.
2. **재평가**: 상위 trial을 다른 split의 5-fold × 10 반복(cv_seed 1)으로 다시 잽니다. 탐색 점수의 winner's curse를 걷어내는 단계입니다.
3. **nested CV**: 외부 5-fold × 4 = 20 fold. 각 외부 fold 안에서 내부 CV로 threshold를 고르고, 최종 예측(refit 또는 fold 앙상블)까지 끝낸 뒤 외부 fold로 점수를 냅니다. threshold 선택까지 포함한 **정직한 추정**입니다.
4. **최종 선택 규칙(사전 고정)**: 모델별로 nested macro F1이 가장 높은 (설정, 예측 방식)을 고릅니다. 예측 방식은 refit = 전체 재학습, foldens = CV fold 모델 25개 평균 중 하나입니다.
5. 고정 val split 평가(train 70%로 학습) → **test는 마지막에 한 번만** 돌립니다(아직 실행 전).

점수가 단계마다 줄어드는 모습(winner's curse):

| | 탐색 점수 | 재평가 | nested (정직) |
|---|---|---|---|
| MLP | 0.611–0.618 | 0.591–0.608 | 0.577–0.602 |
| XGB | 0.608–0.622 | 0.587–0.609 | 0.588–0.613 |

threshold를 OOF에서 바로 고른 점수는 정직한 추정보다 약 0.01–0.02 높게 나옵니다(로지스틱 기준 0.573 → 0.551). 그래서 모델 비교는 nested 기준으로 했습니다.

규모: Optuna 6개 study, 2,400 trial(각 20-fold CV), 재평가 95개 설정, ablation 79개, nested 18개 파이프라인. UBAI cpu2(62코어 job 최대 4개 동시)에서 약 2시간 걸렸습니다.

## 3. 같은 조건 비교 (MLP vs XGBoost)

모든 조건에서 threshold 정책, CV split, 탐색 예산(trial 수)이 같습니다. 비교는 nested CV 외부 20 fold에 대한 paired 비교입니다.
NB-corrected는 Nadeau–Bengio의 resampled t-test 보정(fold 간 겹침을 반영해 더 보수적)입니다.

| 조건 | 입력 (두 모델 동일) | 불균형 처리 | 예산 | XGB | MLP | 차이 | p (paired t / NB / Wilcoxon) |
|---|---|---|---|---|---|---|---|
| C0 기본값 | XGB는 NaN 그대로, MLP는 median 대체 | 없음 | 0 | 0.570 | 0.570 | +0.001 | 0.97 / 0.99 / 0.96 |
| P1 | 결측 >50% 열 제거, standard 스케일, median 대체, 전체 특징 | class weight만 (튜닝) | 각 300 | 0.607 (foldens) | 0.596 | +0.011 | 0.49 / 0.78 / 0.60 |
| P2 | 결측 >5% 열 제거, quantile 변환, KNN 대체, ±3 clip | class weight만 (튜닝) | 각 300 | 0.613 (foldens) | 0.577 | +0.036 | 0.015 / 0.29 / 0.021 |
| 각자 최고 | 자유 (전처리, 불균형, 예측 방식 모두 탐색) | 자유 | 600 + 재평가 | 0.613 | 0.602 | +0.011 | 0.39 / 0.72 / 0.52 |

(P1의 refit끼리 비교: XGB 0.597 vs MLP 0.595, p=0.89.)

해석:
- 입력과 불균형 처리를 맞추면 두 모델은 거의 같습니다. P2에서만 naive 검정이 유의하게 나왔는데, 보수적 보정(NB)을 하면 유의하지 않습니다.
- MLP는 class weight만으로는 부족하고 **노이즈 오버샘플링을 더해야** XGB에 근접했습니다(아래 4.2). XGB는 class weight만으로 충분했습니다.
- XGB는 결측을 그대로 두는 기본 처리가 가능하고, 순위 품질(AUC)이 일관되게 높았습니다.

## 4. Ablation (CV 5-fold × 10, train+val, OOF threshold macro F1)

기준 설정을 하나씩만 바꿨습니다. 반복 간 표준편차는 약 ±0.01이고, 두 설정의 차이가 약 0.006 이하면 노이즈로 봅니다.

### 4.1 결측치 처리

| MLP (결측 >5% 열 제거) | F1 | MLP (결측 열 유지, miss_thr 1.0) | F1 | XGBoost | F1 |
|---|---|---|---|---|---|
| 평균 | 0.601 | 평균 | 0.598 | **NaN 그대로 (기본 처리)** | **0.605** |
| 중앙값 | 0.600 | 중앙값 | 0.597 | 평균 대체 | 0.598 |
| 0 | 0.601 | 0 | 0.597 | 중앙값 대체 | 0.598 |
| KNN(5) | 0.601 | KNN(5) | 0.596 | KNN 대체 | 0.597 |
| MICE (iterative) | 0.601 | MICE | 0.596 | MICE 대체 | 0.599 |
| DAE (딥러닝 대체) | 0.600 | DAE | 0.593 | DAE 대체 | 0.598 |

- 대체 방법끼리는 차이가 없습니다. 결측이 전체의 4.5%뿐이고, 결측이 몰린 열은 정보가 적습니다.
- 차이를 만든 쪽은 **결측 많은 열을 빼는 것**입니다. MLP의 결측률 기준을 5% / 20% / 50% / 100%로 바꾸면 0.601 / 0.593 / 0.596 / 0.590입니다.
- XGB는 대체하지 않는 쪽이 약간 낫습니다(+0.006). 트리가 결측 방향을 스스로 학습하기 때문입니다.
- 결측 indicator(결측 여부를 특징으로 추가)는 효과가 없었습니다(0.592–0.599, 기준 0.601).

### 4.2 클래스 불균형 처리

| MLP | F1 | XGBoost | F1 |
|---|---|---|---|
| 없음 | 0.572 | 없음 | 0.596 |
| class weight 14 (= 정상/불량 비율) | 0.590 | scale_pos_weight 14 | 0.598 |
| focal loss (γ=2) | 0.583 | 튜닝된 scale_pos_weight 6.7 + max_delta_step | **0.605** |
| 랜덤 오버샘플링 1:1 | 0.597 | SMOTE 0.5 | 0.590 |
| **오버샘플링 1:1 + 가우시안 노이즈 σ=0.1 (가상 데이터)** | **0.603** | SMOTE 1.0 | 0.586 |
| 오버샘플링 + 노이즈 σ=0.3 | 0.603 | | |
| SMOTE 0.5 / 1.0 | 0.594 / 0.590 | | |

- MLP는 불균형 처리 유무로 +0.031이 갈립니다. 같은 불량 샘플을 복제만 하면 과적합되는데, 노이즈를 섞으면 그게 줄어듭니다.
- XGB는 불균형 처리 효과가 작고(+0.009), SMOTE는 두 모델 모두 손해였습니다.
- threshold 튜닝이 불균형 처리의 상당 부분을 대신합니다. threshold를 0.5로 고정하면 XGB 기준 0.506, 튜닝하면 0.605입니다.

### 4.3 특징 선택과 앙상블

- 특징 선택(ANOVA F, 상호정보량, L1, XGB 중요도, PCA, k = 20/50/100/200)은 두 모델 모두 **전체 특징보다 나빴습니다.** MLP는 0.551–0.595 vs 0.601, XGB는 0.574–0.594 vs 0.605입니다.
- seed 앙상블(5개, 10개)은 OOF F1을 올리지 못했습니다(MLP 0.600 → 0.599 / 0.598, XGB 0.605 → 0.603).
  nested에서 refit과 fold 모델 평균(foldens)의 우열은 설정마다 달랐습니다(XGB P2: refit 0.600 / foldens 0.613, MLP main267: 0.592 / 0.587).

## 5. 최종 설정

**MLP** (`results/ubai/cfg_mlp_main267_pw1.json`, main study trial 267에서 pos_weight만 1로)
- 전처리: 상수 열 제거 → train 결측률 >5% 열 제거(train+val 기준 422개 남음) → quantile(normal) 변환 → KNN(5) 대체 → ±3 clip
- 구조: 3층 MLP 40 → 20 → 10, SiLU, dropout 0.59, input dropout 0.21
- 학습: AdamW lr 5.3e-4, wd 7e-5, cosine, 14 epoch, batch 32, input noise σ=0.018
- 불균형: 불량을 1:1까지 랜덤 오버샘플링하고, 복제본에 가우시안 노이즈 σ=0.16을 더함
- 예측: 5-fold × 5 CV의 fold 모델 25개 평균. threshold는 그 OOF에서 macro F1 최대

**XGBoost** (`results/ubai/cfg_xgb_P2_280.json`, P2 study trial 280)
- 전처리: P2와 같음(결측 >5% 열 제거, quantile, KNN, clip 3)
- 1,414 trees, lr 0.0098, max_depth 3, subsample 0.45, colsample_bytree 0.78, min_child_weight 0.54, gamma 0.75, λ 22.7, scale_pos_weight 3.8, max_delta_step 0.68
- 예측: MLP와 같은 방식(fold 모델 25개 평균 + OOF threshold)

**고정 val split** (train 70%로 학습, val 157칩 중 불량 10개)

| | macro F1 | 불량 F1 | AUC | confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|
| MLP | 0.646 | 0.333 | 0.732 | [[142, 5], [7, 3]] |
| XGBoost | 0.658 | 0.364 | 0.737 | [[139, 8], [6, 4]] |

val의 차이는 불량 1개 차이(TP 3 vs 4)입니다.

**Test (20%, 불량 21개)**: 아직 실행하지 않았습니다. `ubai/test_final.sbatch`로 한 번 돌리면 `results/test_{mlp,xgb}_final.json`이 생깁니다. 스크립트가 덮어쓰기를 거부하므로 한 번만 실행됩니다.

## 6. 재현

```
week8/
  data/secom/            UCI SECOM 원본 (secom.data, secom_labels.data)
  scripts/common.py      로드, 70/10/20 split, macro F1, threshold
  scripts/models.py      전처리(상수/결측 열, 스케일, 대체: mean/median/zero/KNN/MICE/DAE, 선택), MLP(PyTorch), XGBoost
  scripts/evaluate.py    반복 CV + OOF threshold (train+val만)
  scripts/tune.py        Optuna (FIXED_PREP 환경변수 = 같은 조건 모드)
  scripts/reeval.py      상위 trial 재평가
  scripts/ablate.py      one-factor ablation (spec json)
  scripts/protocol.py    nested CV / val / test 파이프라인
  scripts/final.py       nested | val | test (test는 RUN_TEST=1 + 1회)
  scripts/compare.py     nested fold paired 검정
  ubai/*.sbatch          UBAI(cpu2) 실행 스크립트
  results/ubai/          모든 로그 (reeval.jsonl, ablation.jsonl, final_log.jsonl, cfg_*.json)
```

환경: UBAI conda `w8` (py3.12, torch 2.14.1 CPU, xgboost 3.4.1, scikit-learn 1.9.1, optuna 5.0.0). 로컬은 `week8/.venv`에 같은 버전을 설치했습니다.

참고: [UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom), [NHSJS 2026 — A Cost Sensitivity Framework for ML Model Selection in Semiconductor Defect Detection](https://nhsjs.com/2026/a-cost-sensitivity-framework-for-machine-learning-model-selection-in-semiconductor-defect-detection/)
