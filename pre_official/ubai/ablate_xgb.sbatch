#!/bin/bash
#SBATCH -J w8abxgb
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REPEATS=10
python scripts/getcfg.py main_xgb 24 results/base_xgb.json
python scripts/make_spec.py none results/base_xgb.json results/spec_xgb.json
python -W ignore scripts/ablate.py results/spec_xgb.json results/ablation.jsonl 60 > results/ablate_xgb.out 2>&1
