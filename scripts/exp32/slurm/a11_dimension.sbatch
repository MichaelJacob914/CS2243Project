#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp32 A11 (dimensionality): SD3.5-Medium at one generation resolution per job, same checkpoint, same K = 20
# rectified-flow schedule (fixed shift, no resolution-dependent timestep shifting), same prompts and reward.
# Only the state dimension changes: 16 x (RES/8)^2. One process, one GPU. Requeue-safe: run_bench skips rows
# already in the shard CSV, so a preempted job resumes where it stopped.
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
name=a11_sd35_pickscore_res${RES}
$PY run_bench.py --model sd35 --suite t2i --tasks pickscore --K 20 --res "$RES" \
  --n_items "${N_ITEMS:-50}" --lam_rels "${LAM:-0.15}" --no_windows --no_nopt \
  --out "$E32/a11/$name" >> ../../logs/exp32/${name}.log 2>&1
rc=$?
tail -3 ../../logs/exp32/${name}.log
exit $rc
