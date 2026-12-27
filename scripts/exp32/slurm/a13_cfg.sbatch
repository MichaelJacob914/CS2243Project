#!/bin/bash
# A13: conditioning strength. SD3.5-Medium, 512 px, K = 20, PickScore, reduced grid, n = 200 per cell, one cell
# per CFG scale in CFGS (";"-separated). The s = 4.5 point already exists as the A11 512 px cell and is not
# re-run. Measured: 0.60 min per item, so ~2 h per 200-item cell. Resume-safe: run_bench skips items already in results_shard0.csv.
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
source scripts/exp32/slurm/env.sh
source scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
IFS=';' read -ra SCALES <<< "$CFGS"
rc=0
for s in "${SCALES[@]}"; do
  name=a13_sd35_pickscore_cfg${s}
  $PY run_bench.py --model sd35 --suite t2i --tasks pickscore --K 20 --cfg "$s" \
    --n_items "${N_ITEMS:-200}" --lam_rels "${LAM:-0.15}" --no_windows --no_nopt \
    --out "$E32/a13/$name" >> ../../logs/exp32/${name}.log 2>&1 || rc=1
  tail -2 ../../logs/exp32/${name}.log
done
exit $rc
