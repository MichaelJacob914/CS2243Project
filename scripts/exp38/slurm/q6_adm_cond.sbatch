#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 G13 (Q6, the conditioning factor): reward-guidance windows on ADM 256 px with (MODEL=adm, class-conditional)
# and without (MODEL=admu, unconditional) the class condition; same 100 seeded classes and prompts as exp32 admu_t2i /
# dit_t2i, PickScore and aesthetic. Late windows v2 / w16 / v8 / v12 and all at every strength; w0..w12 at .15.
# MODEL=adm writes a new run (runs/adm_t2i, 1 shard); MODEL=admu appends to runs/admu_t2i (its 2 shards).
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
if [ "$MODEL" = adm ]; then shards="0"; nsh=1; else shards="0 1"; nsh=2; fi
for s in $shards; do
  common="--model $MODEL --suite t2i --tasks pickscore,aesthetic --n_items 100 --n_shards $nsh --shard $s --windows_only --save_images 0 --out $E32/runs/${MODEL}_t2i"
  $PY run_bench.py $common --windows_all_lams --windows v2:18-19,w16:16-19,v8:12-19,v12:8-19,all:0-19
  $PY run_bench.py $common --windows w0:0-3,w4:4-7,w8:8-11,w12:12-15
done
