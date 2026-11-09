#!/bin/bash
#SBATCH -J w8search
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
# usage: sbatch ubai/search.sbatch <XGBoost|MLP> <main|same> <study> <trials_per_worker> <workers>
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8/official
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
FAM=$1; SPACE=$2; STUDY=$3; N=$4; W=$5
for w in $(seq 0 $((W-1))); do
  WORKER=$w python -W ignore scripts/search.py $FAM $SPACE $STUDY $N > results/search_${STUDY}_w$w.out 2>&1 &
  [ $w -eq 0 ] && sleep 30   # let worker 0 create the study
done
wait
