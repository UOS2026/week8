#!/bin/bash
#SBATCH -J w8relast
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REPEATS=10
python -W ignore scripts/reeval.py xgb main_xgb 20 results/reeval.jsonl 60 > results/reeval_main_xgb_2.out 2>&1
while squeue -h -j 1064753 2>/dev/null | grep -q .; do sleep 30; done
python -W ignore scripts/reeval.py xgb same_xgb_P1 15 results/reeval.jsonl 60 > results/reeval_same_xgb_P1_2.out 2>&1
