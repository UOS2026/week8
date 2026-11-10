# Week 8 — SECOM 반도체 불량 분류: XGBoost vs MLP

> **상태 (2026-11-09): 완료.** 최종 노트북을 UBAI에서 한 번 실행했습니다(FINAL TEST 1회).
> 제출 파일: `submission/AILAB_w8_2021440014_김명준.ipynb` (+ `SECOM_final_model.joblib`, 실험 CSV)
> 마감: 2026-11-12 (목) 14:00
>
> | | 값 |
> |---|---|
> | 모델 (Validation으로 선택) | Validation Macro-F1 | **Test Macro-F1** (각 1회) |
> |---|---|---|
> | **MLP = 최종 모델** (Optuna trial 472, seed 42, epoch 136, threshold 0.02) | 0.7836 (seed 평균) / 0.7864 | **0.5152** (불량 21개 중 2개 탐지, 오경보 19개) |
> | XGBoost (Optuna trial 238, seed 42, threshold 0.70) | 0.7191 / 0.7191 | **0.5261** (불량 1개 탐지, 오경보 1개) |
>
> 비교 과제이므로 두 모델을 Test로 각각 한 번씩 평가했습니다. 교수님의 FINAL TEST 셀이 한 번 실행되면서 두 모델을 각각 한 번 평가합니다. 최종 모델은 Test 전에 Validation으로 정했습니다.
> 두 모델 모두 Validation보다 크게 떨어졌고(모두 정상으로 판정하면 0.483), Test에서의 차이는 표본 잡음 안에 있습니다. 원인(불량 10개짜리 Validation에서의 선택 편향)은 보고서 §4.3과 §5에 정리했습니다.
> 아래 숫자는 모두 Validation 결과입니다.

## 브랜치

| 브랜치 | 내용 |
|---|---|
| `main` | 교수님이 주신 `AILAB_w8.ipynb`만 |
| `soyeon` | 박소연 작업 전체 (코드, UBAI 결과, 그래프) |

## 지킨 규칙 (공식 노트북)

- 분할은 seed 42 고정, Train/Val/Test = 70/10/20입니다. 개수는 1,096 / 157 / 314이고, 그중 불량은 73 / **10** / 21개입니다.
- 전처리와 모델은 **Train에만** 맞췄습니다. 오버샘플링도 Train 안에서만 했습니다.
- threshold, checkpoint, 하이퍼파라미터, 모델 종류는 모두 **Validation Macro-F1로만** 골랐습니다.
- **Train+Val로 다시 학습하지 않았습니다.** Val과 Test 샘플은 파라미터 업데이트에 쓰지 않았습니다.
- 최종 모델은 XGBoost 하나 또는 MLP 하나입니다. 두 모델을 섞은 앙상블은 쓰지 않습니다.
- 제공된 metric 셀과 최종 Test 셀은 고치지 않았습니다. Test는 모든 설정을 고정한 뒤 한 번만 실행합니다.

## 방법: 교수님 코드에서 한 단계씩

1. **0단계**는 교수님 baseline 코드 그대로입니다(threshold 0.5).
2. 각 단계는 설정 하나만 바꿔 봅니다. 예를 들어 class weight, 결측 처리, 트리 깊이, 층 구조 등입니다.
3. 학습 seed 5개(42–46)의 **Validation Macro-F1 평균**이 오를 때만 그 변경을 남깁니다. Val 불량이 10개뿐이라 seed 하나의 결과는 운에 많이 좌우되기 때문입니다.
4. 마지막에 Optuna(TPE)로 750회 탐색했습니다. 시작점은 손으로 찾은 최고 설정이고, 목적 함수도 같은 5-seed 평균입니다.
5. 최종 모델은 seed 42로 학습한 하나입니다.

![단계별 Validation Macro-F1](results/ubai/ladder_progress.png)

### XGBoost (seed 42–46 평균)

| 단계 | 바꾼 것 | Val Macro-F1 |
|---|---|---|
| 0 | 교수님 baseline, threshold 0.5 (전부 정상으로 판정) | 0.484 |
| 1 | threshold를 Validation에서 선택 | 0.658 |
| 2 | `scale_pos_weight` 30 | 0.668 |
| 4 | `max_depth` 5 | 0.668 |
| 5 | 트리 600개, 학습률 0.05 | 0.677 |
| 8 | L2 1, L1 0.5 | 0.678 |
| 9 | `max_delta_step` 3 | 0.681 |
| 11 | Optuna 750회 (trial 238): depth 2, L1 8.8, 평균 대체, 결측 20% 초과 센서 제외 | **0.719** |

효과가 없었던 단계는 결측 처리, 행/열 샘플링, min_child_weight×gamma, class weight 재조정, 0.001 간격 threshold입니다.

### MLP (seed 42–46 평균)

| 단계 | 바꾼 것 | Val Macro-F1 |
|---|---|---|
| 0 | 교수님 baseline, threshold 0.5 | 0.685 |
| 1 | threshold를 Validation에서 선택 | 0.685 |
| 2 | checkpoint를 "threshold까지 고른 Val 점수"로 선택 | 0.706 |
| 3 | `pos_weight` 2 (BCE) | 0.716 |
| 4 | KNN(5) 결측 대체, 결측 50% 초과 센서 제외 | 0.723 |
| 5 | 표준화 후 ±3으로 자르기 | 0.726 |
| 6 | 은닉층 256-128-64 | 0.744 |
| 13 | Optuna 750회 (trial 472): BatchNorm, 입력 노이즈, 노이즈 섞은 불량 오버샘플링 | **0.784** |

효과가 없었던 단계는 dropout×weight decay, 학습률×epoch, batch×스케줄, 오버샘플링, 입력 노이즈×BN, class weight 재조정입니다. 다만 이 중 몇 가지는 단독으로는 효과가 없었지만, Optuna에서 함께 조합되었을 때는 도움이 되었습니다.

## 같은 조건 비교 (Validation, seed 42–46 평균)

| 조건 | XGBoost | MLP | XGB가 이긴 seed | seed 42 차이의 bootstrap 95% CI |
|---|---|---|---|---|
| 교수님 baseline, threshold 0.5 | 0.484 | 0.685 | 0/5 | [−0.358, +0.003] |
| 교수님 baseline + threshold 선택 | 0.658 | 0.685 | 1/5 | [−0.198, +0.125] |
| 둘 다 MLP의 최종 전처리 | 0.712 | 0.784 | 0/5 | [−0.306, +0.158] |
| 둘 다 XGB의 최종 전처리 | 0.719 | 0.733 | 2/5 | [−0.246, +0.178] |
| 각자 최종 설정 | 0.719 | 0.784 | 0/5 | [−0.298, +0.155] |

- MLP가 모든 조건에서 평균이 높습니다.
- 입력을 XGB 쪽 전처리로 맞추면 차이가 0.014로 줄어듭니다.
- seed 42 모델끼리 비교한 bootstrap 구간은 모두 0을 포함합니다. Val 불량이 10개뿐이라 이 차이가 통계적으로 확실하다고 말할 수는 없습니다.

## 주의할 점

- XGBoost 최종 점수 0.719는 seed 5개 모두에서 같습니다(sd 0). 매번 불량 10개 중 3개를 잡고 오경보는 0개입니다.
- 불량 10개짜리 Validation으로 750번을 골랐으므로 Val 점수는 실제보다 높게 나왔을 수 있습니다. Test 결과로 확인할 부분입니다.
- XGBoost 결과는 PC(Windows)와 UBAI(Linux)에서 조금 다릅니다. 그래서 모든 실험은 UBAI cpu2 n116 한 노드에서 돌렸습니다.

## 폴더

| 경로 | 내용 |
|---|---|
| `AILAB_w8.ipynb` | 교수님 노트북 원본(수정 없음). `build_notebook.py`가 이 파일로 제출 노트북을 만듦 |
| `scripts/official.py` | 노트북에서 제공된 코드를 그대로 옮긴 것 |
| `scripts/v2.py` | 교수님 함수를 확장한 버전. 기본값이면 baseline과 비트 단위로 같음(`check_v2.py`로 확인) |
| `scripts/ladder.py` | 단계별 실험 (`python scripts/ladder.py XGBoost\|MLP [n_jobs]`) |
| `scripts/search2.py` | Optuna 탐색 |
| `scripts/export_steps.py` | 단계 정리 → `steps.json`, 전체 변형 CSV |
| `scripts/same_condition.py` | 같은 조건 비교 + bootstrap |
| `scripts/plot_ladder.py` | 단계별 그래프 |
| `scripts/build_notebook.py` | 제출 노트북 생성 (`--no-test`면 Test 셀 제외) |
| `scripts/preflight.py` | Test 실행 전 점검: 최종 설정의 Val 점수 재현, `predict_candidate()` 일치 (Validation만 사용) |
| `scripts/ensemble_val.py` | 참고 분석(최종 모델 아님): 두 모델의 판정을 OR/AND/순위 평균으로 합친 결과, Validation만 사용 → `results/ubai/ensemble_val.json` |
| `scripts/analysis_val.py` | 보고서용 Validation 분석: bootstrap 구간, threshold/epoch 곡선, 잡은 불량 비교, Optuna 분포 → `results/ubai/analysis_val.json` |
| `scripts/report.md`, `scripts/finalize.py` | Results Report 원문과, 실행된 노트북에 보고서 셀만 넣는 스크립트 |
| `final/` | 최종 실행: `AILAB_w8_final.ipynb`(실행 전) → `AILAB_w8_executed.ipynb`, `SECOM_final_model.joblib`, CSV, sbatch, 로그 |
| `submission/` | 제출용 노트북(실행본 + 보고서 셀만 다름)과 모델, CSV |
| `ubai/*.sbatch` | UBAI Slurm 작업 스크립트 |
| `results/ubai/` | UBAI 결과: 단계별 기록(jsonl), Optuna 기록(journal log), 같은 조건 비교, 그래프, 작업 로그 |
| `results/ubai/before_sdfix/` | 0단계 sd 오류(XGBoost 0.017 → 0)를 고치기 전의 `steps.json`과 전체 변형 CSV (고친 뒤와 다른 곳은 그 sd 값 하나) |
| `results/ubai/cancelled_custom_search/` | 처음 만든 탐색 코드(`w8lib.py`, `search.py`)로 돌리다 중단한 Optuna 기록과 로그. `v2.py`/`ladder.py` 방식으로 바꾸면서 중단했고, 결과로 쓰지 않음 |
| `results/report_theory.md` | 보고서 §1 알고리즘 설명 초안 |
| `runs/` | 노트북 생성 테스트 (Test 제외 실행본) |
| `pre_official/` | 공식 노트북이 나오기 전(11-06)에 한 실험. 규칙이 달라서(Train+Val CV) **결과로 쓰지 않음** |
| `scripts/w8lib.py`, `search.py`, `smoke.py` | 처음 만든 탐색 코드. `v2.py`/`ladder.py`로 대체됨 |

데이터(`data/secom`, UCI SECOM)와 `.venv`는 올리지 않았습니다.

## 다시 돌리기 (UBAI)

```bash
cd ~/ailab_w8/official && conda activate w8
sbatch ubai/ladder.sbatch XGBoost; sbatch ubai/ladder.sbatch MLP
sbatch ubai/search2.sbatch XGBoost opt_xgb 25 30; sbatch ubai/search2.sbatch MLP opt_mlp 25 30
srun -p cpu2 -w n116 -c 22 python scripts/export_steps.py 20
srun -p cpu2 -w n116 -c 22 python scripts/same_condition.py 10
python scripts/plot_ladder.py results/SECOM_ladder_all_variants.csv results/ladder_progress.png
```
