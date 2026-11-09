#!/bin/bash
#SBATCH -J w8nestP2
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTER=4
python scripts/getcfg.py same_xgb_P2 280 results/cfg_xgb_P2_280.json
python -W ignore scripts/final.py nested xgb results/cfg_xgb_P2_280.json xgb_P2_280 1 60 2>&1 | grep -v -i warn
python scripts/compare.py xgb_P2_280 refit mlp_P2_113 refit
python scripts/compare.py xgb_P2_280 foldens mlp_P2_113 foldens
