#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp30: DiT-XL-2-256 per-completion warmth/reward authority (16 images x 20 steps x 32 noises)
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
$PY scripts/exp30/run_image_authority_warmth.py \
  --out $SCRATCH/exp30_image_steering/runs/authority_warmth \
  --n_samples 16 --auth_m 32 --K 20 --cfg 2.0 --batch_size 8
