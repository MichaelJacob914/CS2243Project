#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp20: robomimic guidance runs (scripts/exp19/robomimic_guidance.py), several in parallel on one CPU allocation.
# CMDS_FILE: "#"-separated argument lists for robomimic_guidance.py (or for SCRIPT, e.g. exp23/robomimic_estimators.py).
# Each guidance run skips finished conditions on restart.
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p logs/exp20
IFS='#' read -ra LIST <<< "$(cat $CMDS_FILE)"
for i in "${!LIST[@]}"; do
  $PY ${SCRIPT:-scripts/exp19/robomimic_guidance.py} ${LIST[$i]} >> logs/exp20/${SLURM_JOB_NAME}_$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
