#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp30: high-dimensional image diffusion steering (DiT-XL-2-256, K=20 DDIM)
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
mkdir -p logs/slurm

SCRATCH=/n/netscratch/qianqian_lab/Lab/mgjacob
export HF_HOME=$SCRATCH/exp30_image_steering/cache/hf
export TORCH_HOME=$SCRATCH/exp30_image_steering/cache/torch
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1

PY=$SCRATCH/dsrl-robot/venv/bin/python
echo "host $(hostname) job ${SLURM_JOB_ID:-none} gpu $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | head -1)"
$PY scripts/exp30/run_image_steering.py "$@"
