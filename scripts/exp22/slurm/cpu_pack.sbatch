#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp22: several D3IL CPU python runs in parallel on one allocation. CMDS_FILE: "#"-separated commands, each a python
# script path plus its arguments (run from the repo root with the D3IL venv). Runs resume finished conditions.
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs/exp22
IFS='#' read -ra LIST <<< "$(cat $CMDS_FILE)"
for i in "${!LIST[@]}"; do
  $PY_D3IL ${LIST[$i]} >> logs/exp22/${SLURM_JOB_NAME}_$i.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
