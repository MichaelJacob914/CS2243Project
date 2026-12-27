#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 base screen (pi0.5 on RoboCasa365), venv-pi05-robocasa. Args pass through to scripts/exp38/screen.py; resumes from
# screen.csv after a requeue.
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=$PWD XLA_FLAGS=--xla_gpu_enable_command_buffer= \
  OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$S/exp33_robocasa/venv-pi05-robocasa/bin/python scripts/exp38/screen.py "$@"
