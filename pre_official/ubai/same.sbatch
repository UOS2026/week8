#!/bin/bash
#SBATCH -J w8same
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 52
#SBATCH --mem 64G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REPEATS=4
export FIXED_PREP='{"miss_thr": 0.5, "scale": "standard", "impute": "median", "clip": 0, "select": "none"}'
python -W ignore scripts/tune.py mlp same_mlp_P1 300 24 > results/tune_same_mlp_P1.out 2>&1 &
python -W ignore scripts/tune.py xgb same_xgb_P1 300 24 > results/tune_same_xgb_P1.out 2>&1 &
wait
