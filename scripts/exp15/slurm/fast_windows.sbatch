#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# Fast window estimators (drift / branch-M / bisect-M / per-task constant / ridge) scored against the full measurement,
# 60 states per result dir. Env: DIRS (default: every dir under $WINDOWS_OUT/{main,extra,zoo}). Skips dirs already done.
source scripts/exp15/slurm/env.sh
for d in ${DIRS:-$WINDOWS_OUT/main/* $WINDOWS_OUT/extra/* $WINDOWS_OUT/zoo/*}; do
  [ -e "$d/meta.json" ] && [ ! -e "$d/fastwin.json" ] && { $PY scripts/exp15/fast_windows.py "$d" --n_max 60 || echo "FAILED $d"; }
done
