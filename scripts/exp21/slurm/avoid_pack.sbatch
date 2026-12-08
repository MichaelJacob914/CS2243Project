#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp21: D3IL Avoid steering runs (scripts/exp21/avoid_guidance.py), several in parallel on one CPU allocation.
# CMDS_FILE: "#"-separated argument lists for avoid_guidance.py. Each run skips finished conditions on restart.
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs/exp21
IFS='#' read -ra LIST <<< "$(cat $CMDS_FILE)"
for i in "${!LIST[@]}"; do
  $PY_D3IL scripts/exp21/avoid_guidance.py ${LIST[$i]} >> logs/exp21/${SLURM_JOB_NAME}_$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
