#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp16: pi0.5 critical windows, then spread / Gaussian-null samples (--authority_only), on LIBERO-90 tasks $TASKS.
# Same settings as exp15 (40 states per task, 6 rollout episodes); same output folder, so tasks done there are skipped.
source scripts/exp15/slurm/env.sh
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
P="$PI05/.venv-pi05/bin/python scripts/exp15/pi05_windows.py --suite libero_90 --tasks $TASKS --out $PI05/windows"
$P && $P --authority_only
