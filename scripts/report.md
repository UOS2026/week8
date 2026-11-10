## Results Report [100 points]

> **Test는 비교하는 두 모델(Validation으로 고른 XGBoost 하나, MLP 하나)을 각각 한 번씩만 평가했다** (§0, §5). 실험 설정, checkpoint, threshold, 최종 모델 종류는 모두 Test 전에 **Validation Macro-F1**로만 골랐다. 제공된 FINAL TEST EVALUATION 셀은 수정하지 않았으므로, 두 baseline처럼 비교 대상이 아닌 참고용 행도 함께 출력된다. 이 행들은 어떤 선택에도 쓰지 않았고 이 보고서에서 다루지 않는다. 그 밖의 표와 그림은 모두 Validation 결과이다.

### 0. 결과 요약

| 항목 | 값 |
|---|---|
| 데이터 | SECOM: 칩 1,567개, 센서 590개. 고정 분할(seed 42) Train 1,096 / Validation 157 / Test 314. 불량은 각각 73 / **10** / 21개 |
| 방법 | 교수님 baseline에서 시작해 **한 번에 한 종류씩** 바꾸는 단계별 실험. 각 단계는 학습 seed 5개(42–46)의 Validation Macro-F1 평균이 오를 때만 채택했다. 마지막 단계로 Optuna 탐색을 모델별 750회 했다 |
| 실험 규모 | 설정 1,695개(XGBoost 845, MLP 850) × seed 5개 = 학습 8,475회. UBAI cpu2 서버의 한 노드(n116)에서 실행 |
| Validation 향상 (seed 평균) | **XGBoost 0.484 → 0.719**, **MLP 0.685 → 0.784** (§3, 노트북 §4.1 그래프) |
| 같은 조건 비교 (Validation) | 다섯 가지 조건 모두 MLP의 평균이 높다. 다만 seed 42 모델끼리의 bootstrap 95% 구간은 모두 0을 포함한다 (§4.1) |
| **최종 모델** (Validation으로 선택) | **MLP 하나**: 결측 50% 초과 센서 제외 + KNN(5) 결측 대체, 표준화 후 ±3 자르기, 은닉층 256-128-64 + BatchNorm, 입력 노이즈, 노이즈 섞은 불량 오버샘플링, BCE `pos_weight` 1.85. 학습 seed 42 모델, checkpoint epoch 136/210, **threshold 0.02** |
| 최종 모델의 Validation Macro-F1 | 설정의 seed 평균 0.7836 (선택 기준), seed 42 모델 0.7864 |
| **Test Macro-F1** (모델 종류별 Validation 선택 모델, 각 한 번) | **MLP (최종 모델) 0.5152**: 불량 21개 중 2개 탐지, 오경보 19개, AP 0.146<br>**XGBoost 0.5261**: 불량 21개 중 1개 탐지, 오경보 1개, AP 0.181<br>(모두 정상으로 판정하면 0.483) |
| 해석 | 두 모델 모두 Validation보다 크게 떨어졌다(XGBoost −0.19, MLP −0.27). Test의 차이(0.011)는 불량 판정 하나 수준이라 우열을 말할 수 없다. 불량이 10개뿐인 Validation에서 설정, epoch, threshold를 고른 **선택 편향**이 주된 원인이다. 선택을 더 많이 한 MLP(epoch 선택 추가)가 더 많이 떨어졌다. Validation만으로 확인한 근거는 §4.3, Test 비교는 §5에 정리했다 |
| 참고: 두 모델 결합 (규칙상 최종 모델 아님) | 두 모델이 서로 다른 불량을 잡으므로, 확신하는 판정을 OR로 합치면 Validation Macro-F1이 0.823으로 MLP 단독(0.784)보다 높았다. 확률 순위 평균은 오히려 나빴다. Test로는 평가하지 않았다 (§4.4) |

---

### 1. 알고리즘 설명

#### 1.1 문제와 평가 지표

SECOM은 반도체 공정의 센서 590개 값으로 칩의 정상(0)과 불량(1)을 맞히는 문제이다. Train 1,096개 중 불량은 73개(6.66%)이다. Validation 157개 중에는 불량이 **10개**뿐이다. 모두 정상이라고 답해도 Accuracy는 0.936이지만, 불량 F1이 0이라서 Macro-F1은 0.484가 된다. 그래서 과제는 두 클래스의 F1을 같은 무게로 평균한 **Macro-F1**을 쓴다.

$$\text{Macro-F1}=\tfrac12\left(F1_{pass}+F1_{fail}\right),\qquad F1_c=\frac{2TP_c}{2TP_c+FP_c+FN_c}$$

Validation 불량이 10개뿐이라 불량 하나를 더 맞히거나 놓칠 때마다 점수가 0.02–0.04씩 움직인다. 이 때문에 **실험의 각 단계 판단은 학습 seed 5개(42–46)의 평균**으로 했다(§2).

데이터에는 결측이 많다. 센서 몇 개는 Train의 90.6%가 결측이고(노트북 §2.2 출력), 값이 하나뿐인 상수 센서도 많다. 불량이 드물고, 특징 수(590)가 불량 수(73)보다 훨씬 많다. 그래서 이 문제는 과적합이 쉽고, 평가 점수의 잡음도 크다.

#### 1.2 XGBoost

XGBoost는 회귀 트리 $f_m$을 하나씩 더해 가는 gradient boosting이다 [6]. $p(y=1\mid x)=\sigma(F_M(x))$이고 $F_M=\sum_m f_m$이다. $m$번째 트리는 현재 예측에서의 loss를 2차 Taylor 전개한 목적 함수를 최소화한다.

$$\mathcal L^{(m)}\approx\sum_i\Big[g_i f_m(x_i)+\tfrac12 h_i f_m(x_i)^2\Big]+\gamma T+\tfrac12\lambda\lVert w\rVert^2+\alpha\lVert w\rVert_1$$

logistic loss에서는 $g_i=p_i-y_i$, $h_i=p_i(1-p_i)$이다. 잎 $j$에 들어온 샘플의 합을 $G_j,H_j$라 하면 최적 잎 값은 $w_j^*=-G_j/(H_j+\lambda)$이다. 나눌 때의 이득은 다음과 같다.

$$\text{Gain}=\tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma$$

이 실험에서 바꾼 설정은 이 식의 각 항과 바로 이어진다.
- `scale_pos_weight` $=w_+$는 불량 샘플의 $g_i,h_i$에 $w_+$를 곱한다. 불량을 놓칠 때의 비용이 커지는 효과이다.
- `reg_lambda`(λ), `reg_alpha`(α), `gamma`(γ), `min_child_weight`(잎의 최소 $H$)는 잎 값과 트리 크기를 줄이는 정규화이다. α는 작은 잎 값을 정확히 0으로 만든다. 그래서 이득이 작은 split은 사실상 효과가 없어진다.
- `max_delta_step`은 잎 값 $|w_j|$의 상한이다. 불량이 드물면 $p_i\to0$이 되어 $h_i=p_i(1-p_i)$가 작아지고, $w^*=-G/(H+\lambda)$가 폭주하기 쉽다. 이 상한은 그것을 막는다. XGBoost 문서도 불균형 logistic 회귀에 이 값을 권한다 [2].
- 결측값은 split마다 결측 샘플을 왼쪽과 오른쪽 중 어디로 보낼지(default direction)를 학습해서 처리한다. 그래서 대체(imputation) 없이도 쓸 수 있다.

#### 1.3 MLP

MLP는 표준화된 센서 벡터 $x$를 여러 층 통과시킨 뒤 logit $z$ 하나를 낸다. 각 층은 $h_{l}=\mathrm{Dropout}(\mathrm{ReLU}(\mathrm{BN}(W_l h_{l-1}+b_l)))$이고, BN은 우리가 추가한 선택 사항이다. 학습 loss는 `BCEWithLogitsLoss`이고, `pos_weight` $=w_+$가 불량 항에 곱해진다.

$$\ell(z,y)=-\big[w_+\,y\log\sigma(z)+(1-y)\log(1-\sigma(z))\big],\qquad \frac{\partial\ell}{\partial z}=(1-y)\,\sigma(z)-w_+\,y\,(1-\sigma(z))$$

모델은 **Train에서만** AdamW로 학습한다. 실험에서 바꾼 것은 다음과 같다.
- **Focal loss:** 각 샘플 항에 $(1-p_t)^\gamma$를 곱해서, 이미 쉽게 맞히는 정상 샘플의 비중을 줄인다 [7].
- **노이즈를 섞은 오버샘플링:** 매 epoch마다 Train의 불량 샘플을 다시 뽑아 Gaussian noise를 더한 복제본을 만든다. 불량:정상 비율이 정해진 값이 될 때까지 만든다. 불량 주변에 가상의 불량을 채우는 셈이다(vicinal risk minimization [11]).
- **입력 노이즈와 BatchNorm:** 입력 노이즈는 모든 mini-batch에 작은 Gaussian noise를 더한다. 이는 가중치에 대한 정규화와 비슷하게 작용한다. BatchNorm [12]은 각 층의 입력 분포를 맞춰 학습을 안정시킨다.
- **Checkpoint 선택:** 매 epoch Validation 점수로 가장 좋은 epoch의 가중치를 고른다. Validation은 고르는 데만 쓰고 기울기 계산에는 쓰지 않는다. 주어진 코드는 threshold 0.5에서의 Macro-F1로 epoch를 골랐다. 우리는 threshold를 Validation에서 함께 고른 Macro-F1로 epoch를 고르는 방식(`val_tuned`)도 비교했다.

MLP는 유한한 입력이 필요하다. 그래서 결측값을 Train 통계로 채운다(평균, 중앙값, KNN [13]). 그다음 Train으로 맞춘 StandardScaler로 표준화한다. KNN 대체는 Train에서 가장 비슷한 칩 5개의 값을 평균해 채운다. 그래서 센서끼리의 상관을 이용할 수 있다.

#### 1.4 Threshold와 class weight

Macro-F1은 미분할 수 없어서 학습 loss로 쓸 수 없다. 대신 모델이 낸 확률 $\hat p$에 threshold $t$를 걸어 판정한다($\hat p\ge t$).

**class weight는 확률을 옮긴다.** class weight $w_+$로 학습하면 모델이 맞추는 확률은 대략 $\hat p'=\frac{w_+p}{w_+p+(1-p)}$로 커진다. 즉 class weight와 threshold는 같은 판정 경계를 서로 다른 방법으로 옮긴다.

**baseline의 문제는 threshold였다.** 주어진 XGBoost baseline($w_+=1$)은 Validation에서 불량 확률이 0.5를 넘는 칩이 하나도 없었다. 그래서 모두 정상으로 판정했다(Macro-F1 0.484). 그러나 AP는 0.267로, 무작위 순서의 AP(불량 비율 0.064)보다 훨씬 높았다. 순위는 이미 꽤 맞히고 있었고 threshold만 문제였다는 뜻이다. 그래서 첫 번째로 바꾼 것이 **Validation에서 threshold 고르기**이다.

**좋은 threshold의 이론값.** 확률이 잘 보정(calibrated)되어 있으면 불량 F1을 최대로 만드는 threshold는 그 최대 F1의 절반이다 [14]. 예를 들어 불량 F1 0.5를 낼 수 있는 모델이면 threshold는 0.25 근처가 맞다. 실제로 고른 threshold가 이 값에서 멀다면, 모델의 확률이 보정되어 있지 않다는 신호이다. §4.3에서 이것으로 두 최종 모델을 진단한다.

#### 1.5 Validation으로 고를 때의 선택 편향

Validation 점수 $\hat s_k=s_k+\varepsilon_k$는 참 성능 $s_k$에 표본 잡음 $\varepsilon_k$가 더해진 값이다. 후보 $K$개 중 $\hat s_k$가 가장 큰 것을 고르면, 고른 후보의 $\varepsilon$은 평균적으로 양수이다. 따라서 $\mathbb E[\max_k \hat s_k]\ge\max_k s_k$이다. 후보가 많을수록, 그리고 잡음이 클수록(불량 10개) 이 차이가 커진다 [10].

우리는 같은 불량 10개로 세 가지를 골랐다.
1. 설정 1,695개 중 하나
2. MLP의 경우 epoch 210개 중 하나
3. threshold 99개 중 하나

그래서 최종 Validation 점수는 처음부터 낙관적이라고 봐야 한다. 이 편향은 선택에 쓰지 않은 데이터, 곧 Test에서만 드러난다.

---

### 2. 실험 설계와 지킨 규칙

| 규칙 (공식 노트북) | 이 실험에서 지킨 방법 |
|---|---|
| 고정 분할, 라벨 변환, 평가 정의 유지 | 제공 셀(데이터 로더, FIXED SPLIT, PROVIDED METRICS, FINAL TEST)을 수정하지 않았다 |
| 전처리와 모델은 Train으로만 fit | 열 선택(결측률), 결측 대체, 스케일러, 자르기 기준을 모두 `X_train`으로만 맞췄다. 오버샘플링도 Train의 불량만 복제한다 |
| 모든 설정은 Validation으로 선택 | 단계 채택, Optuna, checkpoint, threshold, 모델 종류를 모두 Validation Macro-F1로 정했다 |
| Train+Validation 재학습 금지 | 최종 모델은 Train만으로 학습한 seed 42 모델 그대로이다 |
| 최종 모델은 XGBoost 하나 또는 MLP 하나 | MLP 하나를 골랐다 (두 모델의 앙상블 없음) |
| Test는 고정 후 한 번 | FREEZE 셀 다음의 FINAL TEST 셀을 한 번 실행했다 |

**코드.** 노트북 §4.0 다음 셀에서 제공된 `train_candidate()`와 `train_mlp()`를 확장해 `train_candidate_v2()`와 `train_mlp_v2()`를 만들었다. 이 함수들을 기본값으로 부르면 제공된 baseline과 **비트 단위로 같은** 확률이 나온다. 이것은 따로 확인했다. 새 선택 사항은 높은 결측률 열 제외, KNN 대체, robust/quantile 스케일링, 자르기, checkpoint 규칙, 노이즈 오버샘플링, 입력 노이즈, BatchNorm, cosine 학습률이다. 확장한 모델도 제공된 `predict_candidate()`로 예측할 수 있다. 학습 때 저장한 Validation 확률과 `predict_candidate()`의 결과가 완전히 같은 것을 Test 실행 전에 확인했다.

**판단 기준.** 각 설정의 점수는 학습 seed 42–46으로 다섯 번 학습한 Validation Macro-F1의 평균이다. threshold는 각 모델마다 제공된 규칙으로 고른다. 이 규칙은 Macro-F1이 같으면 0.5에 가까운 값을, 그것도 같으면 작은 값을 고른다. 최종 모델은 template의 `TRAIN_SEED = 42` 모델 하나이다. seed를 고른 것이 아니라 미리 정해진 seed를 쓴 것이다.

**환경.** XGBoost 결과가 PC(Windows)와 서버(Linux)에서 조금 달랐다. 그래서 모든 실험과 최종 노트북 실행을 UBAI cpu2 서버의 같은 노드에서 했다. 노트북 §4.1이 단계별 설정을 다시 학습한 값은 서버 실험 기록과 소수점 넷째 자리까지 같았다.

---

### 3. 실험 과정과 Validation 결과

노트북 §4.1의 표와 그래프가 채택된 단계를 다시 학습한 결과이다. §4.1b는 각 단계에서 시도한 모든 변형을 보여 준다. 아래 표의 숫자는 모두 seed 5개 평균 Validation Macro-F1이다.

#### 3.1 XGBoost

| 단계 | 바꾼 것 (시도한 변형 수) | 채택한 값 | Val Macro-F1 | 변화 |
|---|---|---|---|---|
| 0 | 교수님 baseline, threshold 0.5 | — | 0.4836 | |
| 1 | threshold를 Validation에서 선택 | 제공 규칙, 0.01 간격 | 0.6582 | **+0.175** |
| 2 | `scale_pos_weight` (7: 1, 2, 3.74, 7, 14.0, 20, 30) | 30 | 0.6682 | +0.010 |
| – | 결측 처리 (14: native/평균/중앙값/KNN × 결측률 기준) | 채택 없음 | (0.628–0.668) | 0 |
| 3 | `max_depth` (7: 1–8) | 5 | 0.6683 | +0.000 |
| 4 | 트리 수 × 학습률 (9) | 600 × 0.05 | 0.6771 | +0.009 |
| – | 행/열 샘플링 (20), `min_child_weight` × `gamma` (12) | 채택 없음 | | 0 |
| 5 | L2 × L1 (12) | λ 1, α 0.5 | 0.6778 | +0.001 |
| 6 | `max_delta_step` (4) | 3 | 0.6810 | +0.003 |
| – | class weight 재조정 (7), threshold 0.001 간격 (1) | 채택 없음 | | 0 |
| 7 | **Optuna TPE 750회** (단계 6에서 시작) | trial 238 | **0.7191** | **+0.038** |

- **가장 큰 효과는 threshold였다** (+0.175, §1.4). 그 뒤 손으로 바꾼 단계들은 모두 합쳐 +0.023에 그쳤다. 각 단계의 seed 간 표준편차(0.015–0.050)보다 작은 변화도 있었다.
- **Optuna가 찾은 설정은 손으로 찾은 것과 방향이 반대였다.** 손으로 찾은 설정은 깊이 5, 트리 600개였다. Optuna의 설정은 **깊이 2의 얕은 트리 68개**, 학습률 0.025, 강한 L1(α 8.8)과 L2(λ 4.3), γ 0.52, `min_child_weight` 5.9, `scale_pos_weight` 13.6, `max_delta_step` 6.6, 열 샘플링 0.72이다. 입력은 평균 대체이고 결측 20% 초과 센서를 뺐다(436개 사용). 이 모델은 Train으로 fit한 트리 전체에서 **센서 42개만** 썼다. 표본이 적은 문제에서 단순한 모델이 낫다는 것과 맞는다.
- 750회 중 588회가 손으로 찾은 최고값(0.681)을 넘었다. 손으로 한 단계 탐색은 한 번에 한 종류만 바꾸므로, 정규화와 트리 크기와 결측 처리를 **함께** 바꿔야 좋아지는 조합을 찾지 못했다.

#### 3.2 MLP

| 단계 | 바꾼 것 (시도한 변형 수) | 채택한 값 | Val Macro-F1 | 변화 |
|---|---|---|---|---|
| 0 | 교수님 baseline, threshold 0.5 | — | 0.6853 | |
| 1 | threshold를 Validation에서 선택 | (모든 seed에서 0.5가 그대로 최선) | 0.6853 | 0 |
| 2 | checkpoint 규칙 (3: 0.5 기준 / threshold 포함 / 마지막 epoch) | threshold 포함 (`val_tuned`) | 0.7055 | +0.020 |
| 3 | class weight와 loss (10: `pos_weight` × BCE/focal) | `pos_weight` 2, BCE | 0.7160 | +0.011 |
| 4 | 결측 처리 (12: 중앙값/평균/KNN × 결측률 기준) | KNN(5), 결측 50% 초과 센서 제외 | 0.7229 | +0.007 |
| 5 | 스케일링과 자르기 (9) | 표준화 후 ±3 | 0.7260 | +0.003 |
| 6 | 은닉층 (7) | 256-128-64 | 0.7444 | **+0.018** |
| – | dropout × weight decay (12), 학습률 × epoch (12), batch × 스케줄 (6), 노이즈 오버샘플링 (13), 입력 노이즈 × BN (8), class weight 재조정 (5), threshold 0.001 간격 (1) | 채택 없음 | (0.699–0.744) | 0 |
| 7 | **Optuna TPE 750회** (단계 6에서 시작) | trial 472 | **0.7836** | **+0.039** |

- **checkpoint 규칙이 threshold보다 중요했다.** baseline MLP는 0.5에서 이미 불량을 3개 잡았다. 그래서 threshold를 따로 골라도 점수가 오르지 않았다. 대신 epoch를 고를 때 threshold까지 함께 고르게 하자 +0.020이 올랐다. 0.5에서는 좋지 않지만 순위는 좋은 epoch를 고를 수 있게 되었기 때문이다.
- **KNN 대체와 자르기는 작지만 꾸준한 효과를 냈다.** 센서끼리 상관이 높아서, 비슷한 칩의 값으로 채우는 편이 중앙값보다 정보가 많다. ±3 자르기는 아주 큰 이상값이 첫 층을 지배하는 것을 막는다.
- **혼자서는 효과가 없던 기법이 Optuna에서는 함께 쓰였다.** 노이즈 오버샘플링과 입력 노이즈×BN은 단계별 실험에서는 하나씩 넣으면 효과가 없었다. Optuna의 최고 설정은 **BatchNorm + 입력 노이즈(σ 0.196) + 노이즈 오버샘플링(불량:정상 0.25, σ 0.488) + dropout 0.26 + `pos_weight` 1.85 + 학습률 0.0022, 210 epoch**를 모두 함께 쓴다. 이 기법들은 서로를 보완하는 정규화라서 함께 넣어야 효과가 났다. 오버샘플링은 매 epoch 노이즈 섞은 불량 복제본 182개를 새로 만든다.

#### 3.3 최종 선택

노트북 §4.1c(EDITABLE 셀)는 다음 순서로 최종 모델을 고른다.
1. 두 baseline과 채택된 단계 2–7을 후보로 모은다(모델별 7개씩).
2. 각 후보의 threshold를 Validation에서 고른다.
3. seed 평균 Validation Macro-F1이 가장 높은 후보를 고른다.

| 모델 종류별 최고 (seed 42 모델) | threshold | Val Macro-F1 (seed 평균) | Val Macro-F1 | Fail Precision | Fail Recall | AP |
|---|---|---|---|---|---|---|
| XGBoost 단계 7 (Optuna) | 0.70 | 0.7191 | 0.7191 | 1.00 | 0.30 | 0.381 |
| **MLP 단계 7 (Optuna)** | **0.02** | **0.7836** | **0.7864** | 0.60 | 0.60 | 0.350 |

MLP가 선택되었다. 노트북 §4.2의 그림은 선택된 MLP에서 threshold에 따른 점수 변화와 두 혼동행렬(0.5, 0.02)을 보여 준다.

---

### 4. XGBoost와 MLP 비교 (Validation)

#### 4.1 같은 조건 비교

두 모델의 차이가 모델 종류 때문인지, 입력 처리나 탐색량 때문인지 나누어 보려고 조건을 맞춰 비교했다. 학습 seed 5개를 써서 Train에서만 학습했다. 표의 bootstrap은 seed 42 모델 두 개의 Validation 예측을 같은 행끼리 짝지어 5,000번 다시 뽑은 것이다(`scripts/same_condition.py`).

| 조건 | XGBoost | MLP | XGB − MLP | XGB가 이긴 seed | seed 42 차이의 95% 구간 | P(XGB > MLP) |
|---|---|---|---|---|---|---|
| 교수님 baseline, threshold 0.5 | 0.484 | 0.685 | −0.202 | 0/5 | [−0.358, +0.003] | 0.04 |
| 교수님 baseline + threshold 선택 | 0.658 | 0.685 | −0.027 | 1/5 | [−0.198, +0.125] | 0.29 |
| 둘 다 MLP의 최종 입력 (KNN 대체, 결측 50% 초과 제외) | 0.712 | 0.784 | −0.072 | 0/5 | [−0.306, +0.158] | 0.27 |
| 둘 다 XGBoost의 최종 입력 (평균 대체, 결측 20%) | 0.719 | 0.733 | −0.014 | 2/5 | [−0.246, +0.178] | 0.38 |
| 각자의 최종 설정 | 0.719 | 0.784 | −0.064 | 0/5 | [−0.298, +0.155] | 0.26 |

- **baseline끼리의 큰 차이(−0.20)는 거의 전부 threshold 때문이었다.** threshold를 Validation에서 고르면 차이가 −0.027로 줄어든다.
- **입력을 같게 해도 MLP가 앞섰다.** 다만 XGBoost의 입력(평균 대체)을 쓰면 MLP가 0.784에서 0.733으로 떨어진다. 그래서 차이가 0.014로 줄고, XGBoost가 seed 5개 중 2개에서 이긴다. MLP 우위의 상당 부분은 **KNN 대체와 자르기라는 입력 처리**에서 왔다. XGBoost는 MLP의 KNN 입력을 받아도 0.712로, 자기 입력(0.719)보다 오히려 조금 낮았다. 트리는 split 기준만 보므로 스케일링 같은 단조 변환의 영향을 받지 않고, 결측도 스스로 처리하기 때문이다. (±3 자르기는 MLP에만 적용했다.)
- **통계적으로는 우열을 말하기 어렵다.** seed 평균으로는 MLP가 모든 조건에서 높다. 그러나 seed 42 모델끼리의 차이를 Validation 행 bootstrap으로 보면, 모든 조건에서 95% 구간이 0을 포함한다. 불량 10개로는 0.05–0.07의 차이를 확신할 수 없다. 표 형태 데이터에서는 보통 트리 모델이 강하다고 알려져 있다 [15]. 이 결과는 "MLP가 더 낫다"가 아니라 "**이 Validation에서 MLP가 조금 더 높았다**"로 읽어야 한다.

#### 4.2 두 모델은 서로 다른 불량을 잡는다 (정성 분석)

아래는 seed 42 최종 모델 두 개의 Validation 예측이다(`scripts/analysis_val.py`).

| | XGBoost (t = 0.70) | MLP (t = 0.02) |
|---|---|---|
| 혼동행렬 (TN, FP, FN, TP) | 147, 0, 7, 3 | 143, 4, 4, 6 |
| 불량으로 판정한 칩 | 3개 (전부 진짜 불량) | 10개 (6개 진짜 불량) |
| 정상 칩 확률의 중앙값 / 상위 1% | 0.378 / 0.683 | 0.0003 / 0.720 |
| 불량 칩 확률의 중앙값 | 0.467 | 0.034 |
| 불량 10개의 순위 (157개 중) | 1, 2, 3, 30, 46, 59, 66, 67, 68, 89 | 3, 4, 6, 7, 9, 10, 41, 60, 127, 151 |

- **잡은 불량이 다르다.**
  - 두 모델이 함께 잡은 불량은 2개뿐이다. XGBoost만 잡은 것이 1개, MLP만 잡은 것이 4개이고, 둘 다 놓친 것이 3개이다.
  - 오경보도 겹치지 않는다(XGBoost 0개, MLP 4개).
  - 두 모델의 Validation 확률 순위 상관(Spearman)은 0.11에 불과하다.
  - 두 모델은 같은 센서를 보고도 **전혀 다른 근거로** 불량을 고른다. (규칙상 두 모델의 앙상블은 쓸 수 없다.)
- **XGBoost는 "확실한 불량 3개"만 골라낸다.** 불량 3개가 순위 1–3위이고, 나머지 7개는 30–89위로 정상 칩 사이에 묻혀 있다. 확률은 0.37–0.72의 좁은 띠에 몰려 있다. 깊이 2의 얕은 트리 68개, 작은 학습률, `max_delta_step`이 잎 값을 작게 묶었기 때문이다. 그 결과 threshold 0.70에서는 오경보 없이 3개만 잡힌다(Precision 1.0, Recall 0.3).
- **MLP는 확률을 0과 1로 밀어낸다.** 정상 칩의 절반은 확률이 0.0003보다 작다. 그런데 불량 6개는 0.03–0.99이다. 그래서 0.02라는 아주 낮은 threshold에서 불량 6개와 정상 4개가 잡힌다. 놓친 불량 4개는 확률이 0.0005 이하이고 순위도 41–151위이다. MLP가 **정상이라고 확신한** 불량이다. 이 불량들은 Train의 불량과 다른 유형으로 보인다.
- **XGBoost가 쓴 센서.** XGBoost 최종 모델의 gain 상위 센서는 103, 081, 102, 055, 059, 319, 488, 423, 431, 105번이다. 102·103·105번처럼 번호가 이웃한 센서가 함께 쓰인다. SECOM의 센서 이름은 익명이라 확인할 수는 없지만, 같은 공정 단계의 측정값일 가능성이 있다. 트리 68개가 쓴 센서는 42개이고, gain 1위(132.9)도 10위(77.4)의 1.7배 정도이다. 한 센서가 아니라 여러 센서의 약한 신호를 조금씩 모으는 구조이다.

#### 4.3 Validation 점수가 낙관적인 이유 (Test 전에 Validation만으로 확인)

§1.5의 선택 편향이 실제로 어느 정도인지 Validation만으로 확인했다.

**(1) Validation 표본 잡음.** 최종 모델을 고정하고 Validation 행만 bootstrap하면 Macro-F1의 95% 구간은 다음과 같다.

| 모델 | Val Macro-F1 | 95% 구간 | 표준편차 |
|---|---|---|---|
| MLP | 0.786 | [0.626, 0.907] | 0.073 |
| XGBoost | 0.719 | [0.489, 0.880] | 0.094 |

모델을 고정해도 이만큼 흔들린다. 이 구간은 선택 편향을 포함하지 않으므로, 실제 불확실성은 이보다 크다.

**(2) Optuna 최고값은 분포의 꼬리이다.** MLP의 750회 점수 분포는 다음과 같다.
- 중앙값 0.742, 상위 10% 0.760, 상위 1% 0.775
- 최고 0.7836은 한 번뿐이다(상위 10개 평균 0.778).

seed 5개 평균으로 학습 seed에 따른 잡음은 줄였다. 그러나 750개 설정이 **같은 불량 10개**에 맞춰 경쟁했으므로, 1등의 점수에는 운이 섞여 있다. XGBoost는 0.7191에서 세 trial이 동률이었다. 이 값은 모든 seed에서 "불량 3개, 오경보 0개"라는 같은 결과이다. 불량 수가 적어 점수가 계단처럼 끊겨 있기 때문이다.

**(3) seed 42 모델의 epoch는 뾰족한 봉우리이다.** 최종 MLP(seed 42)의 epoch별 Validation Macro-F1은 다음과 같다.

| epoch | 100 | 110 | 120 | 130 | **136** | 140 | 150 | 160 | 200 | 210 |
|---|---|---|---|---|---|---|---|---|---|---|
| Val Macro-F1 | 0.626 | 0.671 | 0.646 | 0.695 | **0.786** | 0.692 | 0.658 | 0.742 | 0.686 | 0.668 |

- epoch 136만 혼자 높다.
- Train loss는 epoch 1에서 0.81, 30에서 0.023, 210에서 0.0007로 줄어든다. Train(노이즈 복제본 포함)을 거의 외운 상태이다.
- 같은 설정의 다른 seed는 epoch 207, 77, 30, 205를 골랐고, threshold는 0.5, 0.65, 0.4, 0.5였다.
- **설정의 평균 점수(0.784 ± 0.012)는 안정적**이다. 반면 seed 42 모델 하나의 epoch와 threshold는 그렇지 않다.

**(4) threshold 0.02도 뾰족한 봉우리이다.** seed 42 MLP의 Validation Macro-F1은 다음과 같다.

| threshold | 0.01 | **0.02** | 0.03 | 0.04 | 0.05–0.07 | 0.08–0.12 |
|---|---|---|---|---|---|---|
| Val Macro-F1 | 0.756 | **0.786** | 0.748 | 0.705 | 0.720 | 0.671 |

XGBoost의 0.70도 비슷하다. 0.69에서 0.701, 0.70에서 0.719이지만, 0.71에서 0.653이 되고 0.72부터는 모두 정상 판정(0.484)이 된다.

**(5) 보정 진단 (§1.4).**
- **MLP:** Validation 불량 F1은 0.6이다. 보정된 모델이라면 threshold는 약 0.3이고, `pos_weight` 1.85를 반영하면 약 0.44가 맞다. 실제 threshold 0.02는 이보다 20배 작다. Train을 외운 MLP의 확률이 0 쪽으로 과신하고 있다는 뜻이다. 그래서 운영점이 확률 0.02–0.14의 아주 좁은 구간에 놓였다.
- **XGBoost:** 불량 F1 0.46으로 계산한 기대 threshold는 `scale_pos_weight` 13.6 반영 후 약 0.80이다. 실제 0.70과 크게 다르지 않다.

**결론.** Test 전에 이미 다음 사실을 알고 있었다.
- 최종 MLP의 Validation 0.786은 설정 선택, epoch 선택, threshold 선택이 모두 **같은 불량 10개의 운에 유리한 쪽**으로 겹친 값이다.
- 같은 모델도 Validation만으로 0.63–0.91 사이를 오갈 수 있다.

그래도 규칙대로 Validation 점수가 가장 높은 후보를 최종 모델로 고정했다. Test를 본 뒤 다른 후보로 바꾸는 것은 Test로 고르는 것이 되기 때문이다.

#### 4.4 참고: 두 모델을 합친다면 (최종 모델 아님, Validation 분석)

과제 규칙상 최종 예측기는 XGBoost 하나 또는 MLP 하나여야 하므로, 두 모델을 합친 앙상블은 제출 모델로 쓰지 않았다. 그러나 §4.2에서 두 모델이 서로 다른 불량을 잡는 것을 보았다. 그래서 합쳤을 때 얼마나 나아질 수 있는지를 **학문적 참고로 Validation에서만** 분석했다. 이 분석은 어떤 선택에도 쓰지 않았다(`scripts/ensemble_val.py`).

seed 42–46마다 두 최종 모델을 학습하고, 각 모델이 Validation에서 고른 자기 threshold를 그대로 써서 판정을 합쳤다.

| 방법 | 판정 규칙 | Val Macro-F1 (seed 평균 ± sd) | seed 42: 잡은 불량 / 오경보 |
|---|---|---|---|
| XGBoost 단독 | 자기 threshold | 0.719 ± 0.000 | 3 / 0 |
| MLP 단독 (최종 모델) | 자기 threshold | 0.784 ± 0.012 | 6 / 4 |
| **OR** | 둘 중 하나라도 불량이면 불량 (새 파라미터 없음) | **0.823 ± 0.013** | **7 / 4** |
| AND | 둘 다 불량이어야 불량 | 0.653 ± 0.000 | 2 / 0 |
| 순위 평균 | 두 모델의 순위 백분위를 평균한 뒤 Validation에서 threshold 선택 | 0.660 | 2 / 0 |

| threshold와 무관한 순위 품질 (AP, seed 평균) | XGBoost 0.380 | MLP 0.409 | 순위 평균 0.353 |
|---|---|---|---|

- **OR 결합은 seed 5개 모두에서 MLP 단독보다 높았다**(+0.020–0.042, 평균 +0.040). XGBoost는 Validation에서 오경보가 하나도 없는 "확실한 불량" 탐지기이다. 그래서 MLP가 놓친 불량을 오경보 없이 더해 준다. 서로 다른 오류를 내는 모델을 합치면 이득이 생긴다는 앙상블 이론(다양성 [16])과 맞는다.
- **순위 평균은 오히려 나빠졌다.** AP가 각 모델보다 낮다. 두 모델의 순위 상관은 0.11–0.34(평균 0.24)로 거의 독립이다. 각 모델의 정보는 순위 맨 위의 확신하는 몇 개에만 있고, 나머지 순위는 잡음에 가깝다. 이 둘을 평균하면 확신하는 신호가 묽어진다. 이 데이터에서는 "확률을 섞기"보다 "**각자 확신하는 판정을 합치기**"가 맞는 결합 방식이다. 결합 방식이 신호가 있는 위치에 맞아야 앙상블이 효과를 낸다는 점을 보여 준다.
- **한계.**
  - 두 threshold를 같은 Validation에서 골랐으므로 OR의 0.823도 낙관적이다.
  - seed 42의 bootstrap 95% 구간은 OR [0.670, 0.926], MLP 단독 [0.626, 0.907]로 겹친다.
  - 이 결합은 최종 모델이 아니므로 Test로 평가하지 않았다. Test는 비교하는 두 모델만 각각 한 번 평가했다. 다만 §5의 두 혼동행렬만으로 가능한 범위를 계산할 수 있다(§5.3).

---

### 5. Test 결과: 두 모델을 각각 한 번 (FINAL TEST EVALUATION 셀)

이 과제는 두 모델 종류를 비교하는 과제이다. 그래서 **모델 종류마다 Validation으로 고른 최고 모델을 Test로 한 번씩** 평가했다.
- 제공된 FINAL 셀은 FREEZE 셀에서 고정한 두 모델(`frozen_by_family`)을 각각 한 번 평가한다. 두 결과는 같은 실행에서 나왔다.
- 두 모델의 설정과 threshold, 그리고 최종 제출 모델(MLP)은 모두 Test 전에 Validation으로 정했다. Test를 본 뒤에 바꾼 것은 없다.

#### 5.1 두 모델의 Test 성능

| 모델 (Validation으로 고른 것) | Threshold | Accuracy | **Macro-F1** | Balanced Acc. | Fail Precision | Fail Recall | Fail F1 | AP |
|---|---|---|---|---|---|---|---|---|
| XGBoost (Optuna trial 238) | 0.70 | 0.9331 | **0.5261** | 0.5221 | 0.5000 | 0.0476 | 0.0870 | 0.1809 |
| MLP (Optuna trial 472) = **FINAL** | 0.02 | 0.8790 | **0.5152** | 0.5152 | 0.0952 | 0.0952 | 0.0952 | 0.1457 |

혼동행렬은 FINAL 셀 그림의 왼쪽(XGBoost)과 가운데(MLP)에 있다. 오른쪽(FINAL)은 가운데와 같은 모델이다.

| Test | XGBoost: 정상 판정 | XGBoost: 불량 판정 | MLP: 정상 판정 | MLP: 불량 판정 |
|---|---|---|---|---|
| 실제 정상 (293) | 292 | 1 | 274 | 19 |
| 실제 불량 (21) | 20 | **1** | 19 | **2** |

Test의 불량은 21개이므로, 모두 정상으로 판정하면 Macro-F1은 0.483이다.

#### 5.2 Validation과 Test 비교

| | XGBoost Validation | XGBoost Test | MLP Validation | MLP Test |
|---|---|---|---|---|
| Macro-F1 | 0.719 | **0.526** | 0.786 | **0.515** |
| 95% 구간 (행 bootstrap) | [0.489, 0.880] | [0.477, 0.616] | [0.626, 0.907] | [0.462, 0.585] |
| 잡은 불량 / 전체 불량 | 3 / 10 | 1 / 21 | 6 / 10 | 2 / 21 |
| 오경보 | 0 | 1 | 4 | 19 |
| 불량으로 판정한 비율 | 1.9% | 0.6% | 6.4% | 6.7% |
| AP (threshold와 무관한 순위 품질) | 0.381 | 0.181 | 0.350 | 0.146 |
| 무작위 순서의 AP (불량 비율) | 0.064 | 0.067 | 0.064 | 0.067 |

Test의 95% 구간은 위 혼동행렬의 칸 수만 써서 계산했다. 314행을 다시 뽑는 bootstrap을 20,000번 했고, Test를 다시 평가하지는 않았다.

- **두 모델 모두 크게 떨어졌고, Test에서는 우열이 없다.**
  - Validation보다 XGBoost는 0.19, MLP는 0.27 낮다. 둘 다 "모두 정상"(0.483)보다 0.03–0.04 높을 뿐이다.
  - Validation에서는 MLP가 0.064 높았다. Test에서는 XGBoost가 0.011 높다.
  - 그러나 이 차이는 불량 판정 하나 수준이고, 두 모델의 95% 구간은 거의 겹친다.
  - 이는 §4.1의 결론과 같다. Validation에서도 두 모델의 차이는 bootstrap 구간이 0을 포함해 확실하지 않았다. Test 결과는 "**두 모델 모두 이 데이터에서 불량을 거의 일반화하지 못했고, 둘의 차이는 표본 잡음 안에 있다**"로 읽어야 한다.
  - Test를 본 뒤 최종 모델을 XGBoost로 바꾸지 않았다. 그렇게 하면 Test로 고르는 것이 되기 때문이다.
- **선택을 더 많이 한 MLP가 더 많이 떨어졌다.** XGBoost는 설정과 threshold를 Validation으로 골랐다. MLP는 여기에 epoch(210개 중 하나)까지 골랐다. 하락폭은 XGBoost 0.19, MLP 0.27이다.
  - MLP의 Test 0.515는 Validation 구간의 하한(0.626)보다 한참 아래이다. XGBoost의 0.526은 하한(0.489) 근처이다.
  - 고정된 모델의 표본 잡음만으로는 MLP의 하락을 설명할 수 없다. 같은 불량 10개로 여러 번 고른 선택 편향(§1.5, §4.3)이 더해졌고, 선택의 자유도가 클수록 그 편향도 커졌다.
- **순위 자체가 약해졌다.** threshold와 상관없는 AP가 두 모델 모두 절반 이하가 되었다(XGBoost 0.381 → 0.181, MLP 0.350 → 0.146). 따라서 문제는 threshold 하나가 아니다. 모델이 매기는 순위가 Test에서 훨씬 약했다. 그래도 두 AP는 무작위(0.067)의 2.2–2.7배여서, 순위 정보가 전혀 없는 것은 아니다.

#### 5.3 두 모델은 서로 다르게 실패했다 (정성 분석)

- **XGBoost: 너무 보수적이라 거의 판정하지 않았다.**
  - Validation에서 XGBoost는 불량 확률이 상위 1–3위인 "확실한 불량" 3개만 오경보 없이 골랐다(§4.2).
  - threshold 0.70은 Validation에서도 절벽 끝이었다(0.72부터는 아무것도 불량으로 판정하지 않음, §4.3). 정상 칩 확률의 상위 1%(0.683)와도 거의 붙어 있었다.
  - Test에서는 0.70을 넘은 칩이 2개뿐이었다(불량 1, 정상 1). 그래서 Precision은 0.5로 유지되었지만 Recall이 0.05로 떨어졌다.
  - Validation의 "확실한 불량" 같은 유형이 Test에는 거의 없었다고 해석된다.
- **그래도 Test의 세 지표는 모두 XGBoost가 조금씩 앞섰다.** Macro-F1(0.526 vs 0.515), AP(0.181 vs 0.146), 오경보(1개 vs 19개)이다.
  - XGBoost가 불량이라고 하면 실제 불량일 확률(Precision)이 0.5이다. MLP는 0.095이다.
  - 정상 칩을 버리거나 라인을 세우는 것처럼 오경보 하나하나가 비용인 현장이라면, XGBoost처럼 "적게, 확실할 때만" 경보하는 운영점이 더 실용적일 수 있다. 다만 Recall이 0.05라 불량 대부분을 놓치므로, 불량을 놓치는 비용이 큰 현장이라면 어느 모델도 충분하지 않다.
  - 이 해석은 비교한 두 모델의 Test 결과를 설명하는 것이다. 최종 모델은 Test 전에 Validation으로 정한 MLP 그대로이다.
- **MLP: 판정 비율은 유지했지만 엉뚱한 칩을 골랐다.**
  - 불량으로 판정한 비율은 Validation 6.4%, Test 6.7%로 거의 같다. threshold 0.02가 확률 분포의 같은 위치를 자른 것이다.
  - 그러나 그 안에 진짜 불량이 거의 없었다. Precision이 0.60에서 0.095로 떨어졌다.
- **MLP가 놓친 불량 19개.**
  - Validation에서도 MLP는 불량 4개를 확률 0.0005 이하로 "확신하며" 놓쳤다(§4.2). Test에서도 불량 대부분이 0.02 아래로 밀려났다.
  - Train 불량 73개를 외운 MLP는 Train 불량과 닮은 불량만 높은 확률로 올린다. Validation에서 잡은 6개는 그런 경우가 많았고, Test 불량은 그렇지 않았다고 해석된다.
- **MLP의 오경보 19개.** Validation에서 정상 칩의 확률은 절반이 0.0003보다 작았지만, 2.7%(147개 중 4개)는 0.02를 넘었다. Test에서는 이 비율이 6.5%(293개 중 19개)였다. threshold가 0.02처럼 낮으면 정상 칩 확률 분포의 꼬리가 조금만 두꺼워져도 오경보가 바로 늘어난다.
- **두 모델을 합쳤다면? (§4.4, 참고)** OR 결합은 Test에서 따로 평가하지 않았다. 그러나 §5.1의 두 혼동행렬만으로 가능한 범위를 계산할 수 있다.
  - 합친 결과의 진짜 불량은 2–3개, 오경보는 19–20개가 된다. XGBoost가 잡은 불량 1개가 MLP와 겹치는지, XGBoost의 오경보 1개가 MLP의 오경보와 겹치는지에 따라 달라진다.
  - 그러면 Macro-F1은 **0.513–0.538**이다.
  - Validation에서 OR이 MLP 단독보다 0.040 높았던 것은 XGBoost가 오경보 없이 불량 3개를 더해 주었기 때문이다. Test에서는 XGBoost가 불량으로 판정한 칩이 2개뿐이라 더해 줄 것이 거의 없다.
  - 상보성은 실제로 있지만(§4.2), 그것을 살리려면 두 모델 각각의 확신하는 판정이 새 데이터에서도 유지되어야 한다.
- **Validation에서 이미 보였던 위험 신호.** 두 모델의 실패는 §4.3에서 Validation으로 본 신호와 맞는다.
  - XGBoost: threshold가 절벽 끝에 있었다.
  - MLP: threshold가 이론값(약 0.44)보다 20배 낮았다. 고른 epoch는 주변보다 0.09 높은 봉우리였다. seed 42 모델의 운영점도 같은 설정의 다른 seed(threshold 0.4–0.65)와 크게 달랐다.

  모두 "Validation 점수가 이 불량 10개에 특화되어 있다"는 신호였다.

---

### 6. 결론과 한계

**결론.**

- **두 모델 모두 교수님 baseline에서 한 단계씩 개선했다.** Validation Macro-F1(seed 5개 평균)은 다음과 같다.
  - XGBoost: 0.484 → 0.719
  - MLP: 0.685 → 0.784
- **효과가 컸던 것.**
  - XGBoost: threshold 선택(+0.175), Optuna가 찾은 "얕고 강하게 정규화된 트리"(+0.038)
  - MLP: threshold까지 고려한 checkpoint(+0.020), 넓은 3층 구조(+0.018), BatchNorm·입력 노이즈·노이즈 오버샘플링의 조합(+0.039)
  - KNN 결측 대체와 자르기는 MLP에만 도움이 되었다. 트리는 이런 단조 변환과 결측 처리를 스스로 할 수 있기 때문이다(§1.2).
- **같은 조건에서도 MLP의 Validation 평균이 높았다.** 그러나 차이의 상당 부분은 입력 처리에서 왔다. bootstrap 구간은 모두 0을 포함한다. 두 모델은 서로 다른 불량을 잡았다(순위 상관 0.11).
- **Test Macro-F1은 MLP(최종 모델) 0.515, XGBoost 0.526이다.**
  - 두 모델 모두 Validation보다 크게 떨어졌고, "모두 정상"(0.483)보다 조금 높을 뿐이다.
  - Validation에서는 MLP가, Test에서는 XGBoost가 조금 높았다. 그러나 두 차이 모두 표본 잡음 안에 있어, 이 데이터에서 두 모델 종류의 우열은 가릴 수 없다.
  - 하락의 주된 원인은 불량 10개짜리 Validation에서 많은 선택을 한 데서 오는 선택 편향이다. 선택을 더 많이 한 MLP가 더 많이 떨어졌다.
  - Test 전에 Validation만으로도 그 신호(뾰족한 epoch와 threshold, 절벽 끝의 threshold, 보정되지 않은 확률)를 확인할 수 있었다.
  - Test에서는 XGBoost가 Macro-F1, AP, 오경보 모두 조금씩 앞섰다. 오경보 비용이 큰 현장이라면 XGBoost의 보수적인 운영점이 더 실용적일 수 있다.
- **두 모델은 서로를 보완한다 (참고, §4.4).** 두 모델이 확신하는 판정을 OR로 합치면 Validation Macro-F1이 seed 5개 모두에서 MLP 단독보다 높았다(평균 0.823 vs 0.784). 반대로 확률 순위를 평균하면 오히려 나빠졌다. 규칙상 최종 모델로 쓸 수 없어 Test로 평가하지 않았다. 두 혼동행렬로 계산한 Test 범위(0.513–0.538)를 보면, 이 이득은 XGBoost의 확신하는 판정이 새 데이터에서도 유지될 때만 생긴다.

**한계와 다시 한다면 바꿀 점.**

1. **Validation 불량이 10개뿐이다.** 불량 하나에 점수가 0.03–0.04씩 움직인다. bootstrap 구간의 폭도 0.3에 가깝다. seed 평균은 학습 잡음은 줄이지만 Validation 표본의 잡음은 줄이지 못한다. 규칙상 Train+Validation 교차검증이나 재학습은 쓸 수 없었다.
2. **선택 자유도가 너무 컸다.** 설정 1,695개, epoch 210개, threshold 99개를 같은 불량 10개로 골랐다. 다시 한다면 다음을 하겠다.
   - epoch를 이동 평균한 Validation 곡선이나 고정된 epoch 수로 고른다.
   - threshold는 봉우리가 아니라 평평한 구간의 가운데에서 고른다.
   - Optuna는 최고값 하나보다 상위 설정들에 공통인 값으로 정한다.
   - seed 42 모델의 운영점이 같은 설정의 다른 seed와 크게 다를 때 경고로 다룬다.

   이 방법들은 모두 Validation만 쓰므로 규칙 안에서 할 수 있다.
3. **확률 보정이 안 된 MLP.** Train loss가 0.0007까지 내려갈 만큼 Train을 외웠다. 그 결과 threshold가 0.02까지 내려갔다. 더 강한 정규화, 일찍 멈추기, Train 안에서의 보정 같은 방법이 필요하다.
4. **최종 모델은 Validation으로 정한 MLP 그대로이다.** Test에서는 XGBoost가 0.011 높았지만, Test를 본 뒤 모델을 바꾸면 Test로 고르는 것이 되므로 바꾸지 않았다. 두 모델 모두 운영점에 문제가 있었다. XGBoost는 거의 판정하지 않는 쪽(불량 판정 0.6%)으로, MLP는 오경보가 많은 쪽으로 치우쳤다. 다시 한다면 두 모델 모두 threshold를 절벽이나 봉우리가 아닌 평평한 구간에서 고르겠다.
5. **재현성.** XGBoost의 결과는 운영체제에 따라 조금 달랐다. 모든 실험을 같은 서버 노드에서 했고, 노트북의 재학습 값이 실험 기록과 같음을 확인했다. 다른 환경에서는 소수점 셋째 자리부터 다를 수 있다.

---

### 7. 팀 작업 과정과 역할 분담

공식 노트북이 나오기 전에 UCI 공개 SECOM 데이터로 먼저 탐색해 봤다. 그러나 그 실험은 Train+Validation 교차검증을 썼다. 공식 노트북의 규칙(Train으로만 fit, Validation으로만 선택, Train+Validation 재학습 금지)과 맞지 않아, 결과는 쓰지 않고 **제공된 코드에서 처음부터 다시 시작**했다. 먼저 제공 코드를 그대로 옮기고, 확장한 함수가 기본값에서 baseline과 비트 단위로 같은지 확인했다. 그다음 바꿀 요소를 모델별로 정리해 단계 순서를 정했다. 단계가 끝날 때마다 결과를 함께 보고, 다음 단계의 후보를 정했다.

| 팀원 | 맡은 부분 | 한 일 |
|---|---|---|
| 김명준 (팀장) | 알고리즘 설명 (§1), 규칙 검토 | XGBoost의 2차 근사와 정규화 항, MLP의 class weight와 오버샘플링, threshold 이론, 선택 편향을 정리했다. 공식 노트북의 제약을 체크리스트(§2)로 만들어 각 실험을 대조했다. 일정과 제출을 관리했다 |
| 김동윤 | 정성 분석 (§4.2, §4.4, §5.3) | 두 최종 모델이 잡은 불량과 놓친 불량, 확률 분포, 오경보를 비교했다. XGBoost가 쓴 센서를 정리했다. 두 모델을 합쳤을 때의 효과를 Validation에서 분석했다(참고). 두 모델의 Test 혼동행렬과 실패 방식, 각각의 장점을 비교했다 |
| 조명희 | 정량 분석 (§4.1, §4.3, §5.2) | 같은 조건 비교와 bootstrap 구간을 해석했다. Optuna 점수 분포, epoch 곡선, threshold 곡선으로 Validation 점수의 낙관 정도를 Test 전에 확인했다. 두 모델의 Validation–Test 차이를 정리했다 |
| 박소연 | 코드 확장, 서버 실험, 최종 통합 | 제공 함수를 확장(`train_candidate_v2`, `train_mlp_v2`)하고 baseline과 같은지 검사했다. UBAI에서 단계별 실험(설정 195개)과 Optuna(1,500회)를 돌렸다. 노트북 생성 스크립트와 최종 실행(FINAL TEST: 두 모델 각 1회)을 맡았다 |

처음에는 XGBoost의 0.5 판정에서 모든 칩이 정상으로 나와 모델이 아무것도 배우지 못한 줄 알았다. AP를 보고 나서 순위는 맞히고 있고 threshold만 문제라는 것을 알았다(§1.4). 그 뒤로는 한 단계씩 바꾸며 seed 5개 평균이 오르는지만 봤다. 그러다 손으로 한 단계 탐색으로는 함께 바꿔야 효과가 나는 조합을 찾을 수 없다는 것을 알고, 마지막에 Optuna를 더했다. 비교 과제이므로 두 모델을 Test로 각각 한 번씩 평가했다. 두 모델 모두 Validation보다 크게 낮게 나온 것을 보고, 그 원인을 Test가 아닌 Validation 기록(§4.3)에서 찾아 정리했다.

> The authors acknowledge the Urban Big data and AI Institute of the University of Seoul supercomputing resources (http://ubai.uos.ac.kr) made available for conducting the research reported in this paper.

**추가 참고문헌** (아래 References [1]–[5]에 이어서)

[6] T. Chen, C. Guestrin, *XGBoost: A Scalable Tree Boosting System*, KDD 2016. https://arxiv.org/abs/1603.02754

[7] T.-Y. Lin et al., *Focal Loss for Dense Object Detection*, ICCV 2017. https://arxiv.org/abs/1708.02002

[8] T. Akiba et al., *Optuna: A Next-generation Hyperparameter Optimization Framework*, KDD 2019. https://arxiv.org/abs/1907.10902

[9] J. Bergstra et al., *Algorithms for Hyper-Parameter Optimization* (TPE), NeurIPS 2011.

[10] G. C. Cawley, N. L. C. Talbot, *On Over-fitting in Model Selection and Subsequent Selection Bias in Performance Evaluation*, JMLR 11, 2010.

[11] O. Chapelle, J. Weston, L. Bottou, V. Vapnik, *Vicinal Risk Minimization*, NeurIPS 2000.

[12] S. Ioffe, C. Szegedy, *Batch Normalization*, ICML 2015. https://arxiv.org/abs/1502.03167

[13] O. Troyanskaya et al., *Missing value estimation methods for DNA microarrays* (KNN imputation), Bioinformatics 17(6), 2001.

[14] Z. C. Lipton, C. Elkan, B. Naryanaswamy, *Optimal Thresholding of Classifiers to Maximize F1 Measure*, ECML PKDD 2014. https://arxiv.org/abs/1402.1892

[15] L. Grinsztajn, E. Oyallon, G. Varoquaux, *Why do tree-based models still outperform deep learning on tabular data?*, NeurIPS 2022 Datasets and Benchmarks. https://arxiv.org/abs/2207.08815

[16] T. G. Dietterich, *Ensemble Methods in Machine Learning*, Multiple Classifier Systems (MCS) 2000, LNCS 1857.
