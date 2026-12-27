#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 G11 (Q6 on images, second model family): the DiT window-size x strength result (G8) on SD3.5-M (rectified flow,
# 20 steps), DrawBench 100 prompts as the original exp32 cell I4 (2 shards, same CSVs, same base noises and base rows):
# late windows ending at step 19 of size 2 / 4 / 8 / 12 at strengths .05 / .15 / .45, PickScore and aesthetic
# (scripts/exp32/run_bench.py --windows_only; resumes per row).
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
for s in 0 1; do
  $PY run_bench.py --model sd35 --suite t2i --tasks pickscore,aesthetic --n_items 100 --n_shards 2 --shard $s \
    --windows_only --windows_all_lams --windows v2:18-19,w16:16-19,v8:12-19,v12:8-19 --save_images 0 \
    --out $E32/runs/sd35_t2i
done
