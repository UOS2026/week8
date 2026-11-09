#!/bin/bash
#SBATCH -J w8final
#SBATCH -p cpu2
#SBATCH -w n116
#SBATCH -N 1
#SBATCH -c 4
#SBATCH --mem 32G
#SBATCH -o final_%j.out
# Single full run of the submission notebook, including the FINAL TEST cell (run once).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8/official/final
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
date; hostname
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=w8 --ExecutePreprocessor.timeout=-1 \
  AILAB_w8_final.ipynb --output AILAB_w8_executed.ipynb
date
