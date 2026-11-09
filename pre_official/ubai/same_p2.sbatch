#!/bin/bash
#SBATCH -J w8sameP2
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REPEATS=4
export FIXED_PREP='{"miss_thr": 0.05, "scale": "quantile", "impute": "knn5", "clip": 3, "select": "none", "ind_thr": 0.05}'
WORKER=0 python -W ignore scripts/tune.py mlp same_mlp_P2 300 20 > results/tune_same_mlp_P2.out 2>&1 &
for w in 0 1; do
  WORKER=$w python -W ignore scripts/tune.py xgb same_xgb_P2 150 20 > results/tune_same_xgb_P2_w$w.out 2>&1 &
  sleep 20
done
wait
