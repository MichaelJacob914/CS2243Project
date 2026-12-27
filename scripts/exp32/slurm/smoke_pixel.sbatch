#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp32 pixel-space smoke (ADM cond / uncond): every suite on 2 items with a reduced grid; prints timings and peak GPU memory.
set -euo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
O=$E32/runs/smoke_$SLURM_JOB_ID
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
for spec in "adm inverse sr4,box,deblur" "adm t2i aesthetic,pickscore,hps" "admu inverse sr4,box,deblur" "admu t2i aesthetic,pickscore,hps"; do
  set -- $spec
  /usr/bin/time -v $PY run_bench.py --model $1 --suite $2 --tasks $3 --smoke --out $O/$1_$2 2>&1 | grep -vE "it/s\]|Fetching" \
    | grep -E "item|DONE|Error|error|Traceback|File |Maximum resident|Elapsed" || echo "SPEC FAILED: $spec"
  nvidia-smi --query-gpu=memory.used --format=csv
done
$PY - <<PY
import csv, glob
for p in sorted(glob.glob("$O/*/results_shard0.csv")):
    rows = list(csv.DictReader(open(p)))
    print(p.split("/")[-2], len(rows), "rows")
    by = {}
    for r in rows: by.setdefault(r["method"], []).append(float(r["elapsed_s"]))
    print("  mean s/row:", {k: round(sum(v)/len(v), 1) for k, v in by.items()})
    for r in rows[:4] + rows[-3:]: print("  ", {k: r[k] for k in r if r[k] != ""})
PY
