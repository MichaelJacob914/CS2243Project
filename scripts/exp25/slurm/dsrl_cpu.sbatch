#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp25: DSRL (train_adsrl.py) on D3IL Avoid, several runs in parallel on one CPU allocation (device=cpu).
# CMDS_FILE: "#"-separated Hydra override lists for train_adsrl.py; THREADS: torch threads per run.
# Each run uses resume=true (restarts continue from checkpoint/latest.pt).
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4}
IFS='#' read -ra LIST <<< "$(cat $CMDS_FILE)"
for i in "${!LIST[@]}"; do
  $PY_D3IL train_adsrl.py ${LIST[$i]} >> logs/exp25/${SLURM_JOB_NAME}_$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
