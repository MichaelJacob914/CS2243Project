#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp34 image suites on one GPU, in order: ADM-256 class groups, then SD3.5 homonyms. Both scripts skip finished
# groups / words, so a rerun continues. Output: $SCRATCH/exp34/{adm,sd35}.
set -euo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
O=$SCRATCH/exp34
cd scripts/exp34
$PY cond_vs_noise_images.py --model adm --out $O/adm --n_groups ${ADM_GROUPS:-12} --batch 32
$PY cond_vs_noise_sd35.py --out $O/sd35 --batch 16
$PY summarize.py $O/adm $O/sd35
