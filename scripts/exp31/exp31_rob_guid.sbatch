#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
source scripts/exp15/slurm/env.sh
export PYTHONUNBUFFERED=1
echo "host $(hostname) job ${SLURM_JOB_ID:-none} gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
$PY scripts/exp31/robomimic_critic_guidance.py "$@"
