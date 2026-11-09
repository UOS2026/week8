### 1. 알고리즘 설명

#### 1.1 문제와 평가 지표

SECOM은 반도체 공정의 센서 590개 값으로 칩의 정상(0)과 불량(1)을 맞히는 문제이다. Train 1,096개 중 불량은 73개(6.66%)이다. Validation 157개 중에는 불량이 **10개**뿐이다. 모두 정상이라고 답해도 Accuracy는 0.936이지만, 불량 F1이 0이라서 Macro-F1은 0.484가 된다. 그래서 과제는 두 클래스의 F1을 같은 무게로 평균한 **Macro-F1**을 쓴다.

$$\text{Macro-F1}=\tfrac12\left(F1_{pass}+F1_{fail}\right),\qquad F1_c=\frac{2TP_c}{2TP_c+FP_c+FN_c}$$

Validation 불량이 10개뿐이라 불량 하나를 더 맞히거나 놓칠 때마다 점수가 0.02–0.04씩 움직인다. 이 때문에 **실험의 각 단계 판단은 학습 seed 5개(42–46)의 평균**으로 했다(§3).

#### 1.2 XGBoost

XGBoost는 회귀 트리 $f_m$을 하나씩 더해 가는 gradient boosting이다. $p(y=1\mid x)=\sigma(F_M(x))$이고 $F_M=\sum_m f_m$이다. $m$번째 트리는 현재 예측에서의 loss를 2차 Taylor 전개한 목적 함수를 최소화한다.

$$\mathcal L^{(m)}\approx\sum_i\Big[g_i f_m(x_i)+\tfrac12 h_i f_m(x_i)^2\Big]+\gamma T+\tfrac12\lambda\lVert w\rVert^2+\alpha\lVert w\rVert_1$$

logistic loss에서는 $g_i=p_i-y_i$, $h_i=p_i(1-p_i)$이다. 잎 $j$에 들어온 샘플의 합을 $G_j,H_j$라 하면 최적 잎 값은 $w_j^*=-G_j/(H_j+\lambda)$이다. 나눌 때의 이득은 다음과 같다.

$$\text{Gain}=\tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma$$

이 실험에서 바꾼 설정은 이 식의 각 항과 바로 이어진다.
- `scale_pos_weight` $=w_+$는 불량 샘플의 $g_i,h_i$에 $w_+$를 곱한다. 불량을 놓칠 때의 비용이 커지는 효과이다.
- `reg_lambda`(λ), `reg_alpha`(α), `gamma`(γ), `min_child_weight`(잎의 최소 $H$)는 잎 값과 트리 크기를 줄이는 정규화이다.
- `max_delta_step`은 잎 값 $|w_j|$의 상한이다. 불량이 드물면 $p_i\to0$이 되어 $h_i=p_i(1-p_i)$가 작아지고, $w^*=-G/(H+\lambda)$가 폭주하기 쉽다. 이 상한은 그것을 막는다. XGBoost 문서도 불균형 logistic 회귀에 이 값을 권한다 [2].
- 결측값은 split마다 결측 샘플을 왼쪽과 오른쪽 중 어디로 보낼지(default direction)를 학습해서 처리한다. 그래서 대체(imputation) 없이도 쓸 수 있다.

#### 1.3 MLP

MLP는 표준화된 센서 벡터 $x$를 $h_{l}=\mathrm{Dropout}(\mathrm{ReLU}(W_l h_{l-1}+b_l))$로 여러 층 통과시킨 뒤 logit $z$ 하나를 낸다. 학습 loss는 `BCEWithLogitsLoss`이고, `pos_weight` $=w_+$가 불량 항에 곱해진다.

$$\ell(z,y)=-\big[w_+\,y\log\sigma(z)+(1-y)\log(1-\sigma(z))\big],\qquad \frac{\partial\ell}{\partial z}=(1-y)\,\sigma(z)-w_+\,y\,(1-\sigma(z))$$

모델은 **Train에서만** AdamW로 학습한다. 실험에서 바꾼 것은 다음과 같다.
- **Focal loss:** 각 샘플 항에 $(1-p_t)^\gamma$를 곱해서, 이미 쉽게 맞히는 정상 샘플의 비중을 줄인다.
- **노이즈를 섞은 오버샘플링:** 매 epoch마다 Train의 불량 샘플을 다시 뽑아 Gaussian noise를 더한 복제본을 만든다. 불량 주변에 가상의 불량을 채우는 셈이다(vicinal risk minimization). 수업에서 말한 "노이즈를 섞은 가상 데이터"가 이것이다.
- **Checkpoint 선택:** 매 epoch Validation 점수로 가장 좋은 epoch의 가중치를 고른다. Validation은 고르는 데만 쓰고 기울기 계산에는 쓰지 않는다. 주어진 코드는 threshold 0.5에서의 Macro-F1로 epoch를 골랐다. 우리는 threshold를 Validation에서 함께 고른 Macro-F1로 epoch를 고르는 방식도 비교했다.

MLP는 유한한 입력이 필요하다. 그래서 결측값을 Train 통계로 채운다(평균, 중앙값, KNN). 그다음 Train으로 맞춘 StandardScaler로 표준화한다.

#### 1.4 Threshold와 class weight

Macro-F1은 미분할 수 없어서 학습 loss로 쓸 수 없다. 대신 모델이 낸 확률 $\hat p$에 threshold $t$를 걸어 판정한다($\hat p\ge t$). class weight $w_+$로 학습하면 모델이 맞추는 확률은 대략 $\hat p'=\frac{w_+p}{w_+p+(1-p)}$로 커진다. 즉 class weight와 threshold는 같은 판정 경계를 서로 다른 방법으로 옮긴다. 주어진 XGBoost baseline($w_+=1$)은 불량 확률이 거의 0.5를 넘지 않는다. 그래서 0.5에서는 모두 정상으로 판정했다(Macro-F1 0.484). 그러나 AP는 0.267로 무작위(0.064)보다 훨씬 높았다. 순위는 이미 꽤 맞히고 있었고 threshold만 문제였다는 뜻이다. 그래서 첫 번째로 바꾼 것이 **Validation에서 threshold 고르기**이다.
