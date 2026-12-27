#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp32: one run_bench.py invocation on one GPU; all arguments pass through ("$@" or ARGS). Requeue-safe (skips rows
# already in the shard CSV).
set -euo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
$PY run_bench.py ${ARGS:-} "$@"
