#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp32 A10 (step-count invariance): several run_bench.py invocations, one process per GPU on this job's GPUs.
# RUNS is ";"-separated, one "<model>|<suite>|<tasks>|<K>" per process (sbatch --export splits on commas, so the
# separator is ";"). Each process writes its own --out directory and is requeue-safe: run_bench skips rows already
# in the shard CSV, so a preempted job resumes where it stopped.
set -uo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
cd scripts/exp32
IFS=';' read -ra SPECS <<< "$RUNS"
pids=()
g=0
for spec in "${SPECS[@]}"; do
  IFS='|' read -r MODEL SUITE TASKS K <<< "$spec"
  name=a10_${MODEL}_${TASKS}_K${K}
  CUDA_VISIBLE_DEVICES=$g $PY run_bench.py --model "$MODEL" --suite "$SUITE" --tasks "$TASKS" --K "$K" \
    --n_items "${N_ITEMS:-50}" --lam_rels "${LAM:-0.15}" --no_windows --no_nopt \
    --out "$E32/a10/$name" >> ../../logs/exp32/${name}.log 2>&1 &
  pids+=($!); echo "run $name pid $! gpu $g"
  g=$((g + 1))
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
for spec in "${SPECS[@]}"; do
  IFS='|' read -r MODEL SUITE TASKS K <<< "$spec"
  tail -2 ../../logs/exp32/a10_${MODEL}_${TASKS}_K${K}.log
done
exit $fail
