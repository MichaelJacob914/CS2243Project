#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp16 cross-model: pi0 (pi0_libero, DSRL-pi0's openpi fork) critical windows, then spread / Gaussian-null samples,
# on LIBERO $SUITE tasks $TASKS (same measurement as pi0.5; pi05_windows.py --model pi0). Resumable.
source scripts/exp15/slurm/env.sh
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.85
P="$PI05/.venv-pi0/bin/python scripts/exp15/pi05_windows.py --model pi0 --suite ${SUITE:-libero_10} --tasks $TASKS --out $PI05/windows_pi0"
$P && $P --authority_only
