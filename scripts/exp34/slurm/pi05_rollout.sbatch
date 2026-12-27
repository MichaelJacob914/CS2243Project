#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp34 pi0.5 LIBERO-Object rollouts: vague / instructed prompts and prompt swaps at flow steps 2-8 (conditions in
# cond_vs_noise_pi05.py). Finished (condition, task) pairs are skipped on rerun. Output: $SCRATCH/exp34/pi05.
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
source scripts/exp15/slurm/env.sh
source $PI05/.venv-pi05/bin/activate
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_enable_command_buffer= JAX_COMPILATION_CACHE_DIR=$PI05/jax_cache
python scripts/exp34/cond_vs_noise_pi05.py --mode rollout --out $SCRATCH/exp34/pi05 --n_envs 8 --batch 8 "$@"
