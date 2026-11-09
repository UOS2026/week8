#!/bin/bash
#SBATCH -J w8nestmore
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTER=4
python scripts/getcfg.py main_xgb 566 results/cfg_xgb_main566.json
python scripts/getcfg.py main_xgb 569 results/cfg_xgb_main569.json
python scripts/getcfg.py same_mlp_P1 195 results/cfg_mlp_P1_195.json
python scripts/getcfg.py same_mlp_P1 289 results/cfg_mlp_P1_289.json
for c in mlp_P1_195 mlp_P1_289; do python -W ignore scripts/final.py nested mlp results/cfg_$c.json $c 1 60 2>&1 | grep -v -i warn; done
for c in xgb_main566 xgb_main569; do python -W ignore scripts/final.py nested xgb results/cfg_$c.json $c 1 60 2>&1 | grep -v -i warn; done
