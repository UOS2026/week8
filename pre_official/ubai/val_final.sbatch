#!/bin/bash
#SBATCH -J w8val
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTER=4
while squeue -h -j 1064886 2>/dev/null | grep -q .; do sleep 20; done
python scripts/getcfg.py same_xgb_P1 186 results/cfg_xgb_P1_186.json
python -W ignore scripts/final.py nested xgb results/cfg_xgb_P1_186.json xgb_P1_186 1 60 2>&1 | grep -v -i warn
python scripts/compare.py xgb_P1_186 refit mlp_P1_277 refit
python scripts/compare.py xgb_P1_186 foldens mlp_P1_277 foldens
# fixed val split (train 70% -> val 10%), selected pipelines, validation only
SCORE_MODE=foldens python -W ignore scripts/final.py val mlp results/cfg_mlp_main267_pw1.json mlp_final 1 60 2>&1 | grep -v -i warn
SCORE_MODE=foldens python -W ignore scripts/final.py val xgb results/cfg_xgb_P2_280.json xgb_final 1 60 2>&1 | grep -v -i warn
SCORE_MODE=refit python -W ignore scripts/final.py val mlp results/cfg_mlp_main267_pw1.json mlp_final_refit 1 60 2>&1 | grep -v -i warn
SCORE_MODE=refit python -W ignore scripts/final.py val xgb results/cfg_xgb_P2_280.json xgb_final_refit 1 60 2>&1 | grep -v -i warn
