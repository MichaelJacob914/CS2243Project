#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
SCRATCH=/n/netscratch/qianqian_lab/Lab/mgjacob
export HF_HOME=$SCRATCH/exp30_image_steering/cache/hf
export TORCH_HOME=$SCRATCH/exp30_image_steering/cache/torch
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
$SCRATCH/dsrl-robot/venv/bin/python scripts/exp30/run_bon_n128.py
