#!/bin/bash
#SBATCH -J w8nestmlp
#SBATCH -p cpu2
#SBATCH -N 1
#SBATCH -c 62
#SBATCH --mem 96G
#SBATCH -o results/slurm_%j.out
source ~/miniconda3/etc/profile.d/conda.sh && conda activate w8
cd ~/ailab_w8
export PYTHONWARNINGS=ignore OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OUTER=4
python scripts/getcfg.py main_mlp 267 results/cfg_mlp_main267.json
python scripts/getcfg.py main_mlp 267 results/cfg_mlp_main267_pw1.json '{"pos_weight": 1.0}'
python scripts/getcfg.py same_mlp_P1 277 results/cfg_mlp_P1_277.json
echo '{"impute": "median", "n_layers": 2, "width": 128, "epochs": 100, "lr": 0.001}' > results/cfg_mlp_default.json
echo '{"impute": "median", "C": 0.01}' > results/cfg_logreg.json
for c in mlp_main267 mlp_main267_pw1 mlp_P1_277 mlp_default; do
  python -W ignore scripts/final.py nested mlp results/cfg_$c.json $c 1 60 2>&1 | grep -v -i warn
done
python -W ignore scripts/final.py nested mlp results/cfg_mlp_main267.json mlp_main267_s5 5 60 2>&1 | grep -v -i warn
python -W ignore scripts/final.py nested logreg results/cfg_logreg.json logreg 1 60 2>&1 | grep -v -i warn
