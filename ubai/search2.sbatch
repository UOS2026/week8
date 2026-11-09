#!/bin/bash
#SBATCH -J w8opt
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
# usage: sbatch ubai/search2.sbatch <XGBoost|MLP> <study> <trials_per_worker> <workers>
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8/official
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
for w in $(seq 0 $(($4-1))); do
  WORKER=$w python -W ignore scripts/search2.py $1 $2 $3 > results/search2_$2_w$w.out 2>&1 &
  [ $w -eq 0 ] && sleep 40   # worker 0 creates the study and enqueues the ladder best
done
wait
