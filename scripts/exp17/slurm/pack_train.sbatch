#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp17: up to 4 pi0.5 DSRL runs packed in one 4-GPU job, one GPU each (scripts/exp15/slurm/pi05_train.sbatch per
# run, exp12 recipe). RUNS: ";"-separated "SUITE|TASKS|K|SEED" (TASKS space-separated; several = one multi-task
# agent). Shared env: STEPS, EVERY, MAXW, RUNS_SUB (default exp17), EXTRA (applies to every run in the pack).
# Each run resumes from its own checkpoint, so a requeued pack continues all four; a finished run exits at startup.
# Sizing (E1 #74 k6, measured 2026-12-01): ~27 GB RSS, ~1.5 cores average, 400k env steps ~4 h -> 8 CPUs, 48 GB
# (RUN_MEM). A 6-task agent keeps 6 simulators per worker: >48 GB (OOM-killed at 48-50 GB, job 65380597) -> 120G.
# The job exits non-zero (FAILED in sacct) if any run failed.
source scripts/exp15/slurm/env.sh
export RUNS_SUB=${RUNS_SUB:-exp17}
IFS=';' read -ra SPECS <<< "$RUNS"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r S T K SD <<< "$spec"
  echo "run: suite=$S tasks=[$T] k=$K seed=$SD"
  SUITE=$S TASKS=$T K=$K SEED=$SD srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=${RUN_MEM:-48G} \
    bash scripts/exp15/slurm/pi05_train.sbatch &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
