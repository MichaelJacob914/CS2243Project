#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 G8 (Q6 on images): window size x strength for gradient guidance, appended to the finished exp32 runs (same items,
# base noises and base rows; scripts/exp32/run_bench.py --windows_only, resumes per row).
#   DiT t2i (100 classes), PickScore and aesthetic: late windows ending at step 19 of size 2 / 4 / 8 / 12 at every strength
#   (.05 / .15 / .45); size 1 (k19) and 20 (all) exist.
#   ADM inverse (100 ImageNet val images), sr4 and deblur: halves (0-9, 10-19) and a middle 8 (4-11) at .15; all exists.
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
R=$E32/runs
$PY run_bench.py --model dit --suite t2i --tasks pickscore,aesthetic --n_items 100 --windows_only --windows_all_lams \
  --windows v2:18-19,w16:16-19,v8:12-19,v12:8-19 --save_images 0 --out $R/dit_t2i
$PY run_bench.py --model adm --suite inverse --tasks sr4,deblur --n_items 100 --windows_only --lam_rels 0.15 \
  --windows h0:0-9,h10:10-19,m4:4-11 --save_images 0 --out $R/adm_inverse
