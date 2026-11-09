#!/bin/bash
#SBATCH -J w8abmlp
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 REPEATS=10
python scripts/make_spec.py results/base_mlp.json none results/spec_mlp.json
python -W ignore scripts/ablate.py results/spec_mlp.json results/ablation.jsonl 50 > results/ablate_mlp.out 2>&1
