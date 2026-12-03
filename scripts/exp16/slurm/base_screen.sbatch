#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp16 step 1: plain pi0.5 base success (query_freq 10, full noise, 50 episodes) on the LIBERO-90 candidates whose
# 20-episode exp11 base was 0.05-0.6 (scripts/pi0/base_eval.py, as exp12's base re-check). Env: TASKS, OUT.
# INSTALL=1 also builds the pi0 venv + checkpoint in the background (pi05_windows/install_pi0.sh; network-bound).
source scripts/exp15/slurm/env.sh
[ "${INSTALL:-0}" = 1 ] && { bash /n/home12/mgjacob/steering-timing-poc-20261021/pi05_windows/install_pi0.sh > logs/slurm/install_pi0_${SLURM_JOB_ID}.log 2>&1 & }
source $PI05/.venv-pi05/bin/activate
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$PI05/jax_cache
python scripts/pi0/base_eval.py --model pi05 --noise full --query_freq 10 --suite libero_90 --tasks $TASKS \
  --episodes 50 --n_envs 16 --out $OUT
wait
