#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 G10 (Q6 on images, the frequency explanation): does the guidance window track the frequencies the measurement
# constrains? ADM inverse super-resolution at factors 2 / 8 / 16 (sr4 exists), 100 ImageNet val images, lam_rel .15,
# 4-step windows w0..w16, halves h0 / h10, middle m4, all (scripts/exp32/run_bench.py --windows_only, resumes per row).
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
$PY run_bench.py --model adm --suite inverse --tasks sr2,sr8,sr16 --n_items 100 --windows_only --lam_rels 0.15 \
  --windows w0:0-3,w4:4-7,w8:8-11,w12:12-15,w16:16-19,h0:0-9,h10:10-19,m4:4-11,all:0-19 --save_images 0 \
  --out $E32/runs/adm_inverse_freq
