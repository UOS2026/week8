#!/bin/bash
# FINAL TEST - run ONCE, only after the user's go. fit on train+val (80%), threshold from 5x5 CV OOF, score test (20%).
#SBATCH -J w8test
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RUN_TEST=1 SCORE_MODE=foldens
python -W ignore scripts/final.py test mlp results/cfg_mlp_main267_pw1.json mlp_final 1 60 2>&1 | grep -v -i warn
python -W ignore scripts/final.py test xgb results/cfg_xgb_P2_280.json xgb_final 1 60 2>&1 | grep -v -i warn
