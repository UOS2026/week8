#!/bin/bash
#SBATCH -J w8nestxgb
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTER=4
python scripts/getcfg.py main_xgb 24 results/cfg_xgb_main24.json
python scripts/getcfg.py main_xgb 173 results/cfg_xgb_main173.json
python scripts/getcfg.py same_xgb_P1 18 results/cfg_xgb_P1_18.json
python scripts/getcfg.py same_mlp_P2 113 results/cfg_mlp_P2_113.json
echo '{}' > results/cfg_xgb_default.json
for c in xgb_main24 xgb_main173 xgb_P1_18 xgb_default; do
  python -W ignore scripts/final.py nested xgb results/cfg_$c.json $c 1 60 2>&1 | grep -v -i warn
done
python -W ignore scripts/final.py nested mlp results/cfg_mlp_P2_113.json mlp_P2_113 1 60 2>&1 | grep -v -i warn
python -W ignore scripts/final.py nested xgb results/cfg_xgb_main24.json xgb_main24_s5 5 60 2>&1 | grep -v -i warn
