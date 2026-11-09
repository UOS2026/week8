#!/bin/bash
#SBATCH -J w8mlp
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REPEATS=4
for w in 0 1 2; do
  WORKER=$w python -W ignore scripts/tune.py mlp main_mlp 200 20 > results/tune_main_mlp_w$w.out 2>&1 &
  sleep 20
done
wait
