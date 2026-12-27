#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 G12 (Q6 on images, inverse problems on a second model): G8's ADM inverse windows on DiT-XL/2 (latent, 20 steps),
# the exp32 dit_inverse run's 100 ImageNet images, sr4 and deblur, lam_rel .15: halves h0 (0-9) / h10 (10-19) and the
# middle m4 (4-11); 4-step windows and all exist (scripts/exp32/run_bench.py --windows_only, resumes per row).
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
$PY run_bench.py --model dit --suite inverse --tasks sr4,deblur --n_items 100 --windows_only --lam_rels 0.15 \
  --windows h0:0-9,h10:10-19,m4:4-11 --save_images 0 --out $E32/runs/dit_inverse
