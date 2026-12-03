#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# pi0.5 critical windows on LIBERO tasks (scripts/exp15/pi05_windows.py; ~16 s per state, 40 states per task).
# Env: ARGS, passed through, e.g. "--suite libero_90 --tasks 14 28 77 --out <dir>" (add --authority_only for the
# spread / Gaussian-null samples). Exclude MIG nodes: LIBERO's EGL rendering fails there. Resumable.
source scripts/exp15/slurm/env.sh
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
$PI05/.venv-pi05/bin/python scripts/exp15/pi05_windows.py $ARGS
