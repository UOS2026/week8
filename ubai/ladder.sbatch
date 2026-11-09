#!/bin/bash
#SBATCH -J w8ladder
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
# usage: sbatch ubai/ladder.sbatch <XGBoost|MLP>
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8/official
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -W ignore scripts/ladder.py $1 30 > results/ladder_$1.out 2>&1
