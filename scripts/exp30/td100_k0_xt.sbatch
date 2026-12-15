#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# Input-matched k0 + x_T control on Charles's headline robomimic transport td100 checkpoint.
# Exact match to cfg/adsrl/transport.yaml (9M env steps, K=20 DDIM, 200 det+stoch evals every 8000 vec steps),
# ONLY changing steer.xT_inputs=actor_noise_critic at steer.k=0 (the exact input k=3 and k=5 received).
# Requeue-safe (resume=true, hourly checkpoints).
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
source scripts/exp15/slurm/env.sh

SEED=${1:?pass seed}
STEPS=${2:-9000000}
EVAL_INT=${3:-8000}
NUM_EVALS=${4:-200}

BASE_CKPT=$SCRATCH/dsrl-robot/log/robomimic-pretrain/transport/transport_pre_diffusion_mlp_ta8_td100_ddim-100steps_size2048/2025-04-21_08-40-08_47/checkpoint/state_3000.pt
NORM_PATH=$SCRATCH/dsrl-robot/log/robomimic/transport/normalization.npz
OUT_DIR=$SCRATCH/exp30_td100_xt

echo "td100 input-matched k0+xT | seed=$SEED steps=$STEPS eval_int=$EVAL_INT num_evals=$NUM_EVALS"
$PY train_adsrl.py --config-name=transport \
  resume=true use_wandb=False wandb.mode=disabled \
  seed=$SEED log_dir=$OUT_DIR \
  base_policy_path=$BASE_CKPT normalization_path=$NORM_PATH \
  train.total_timesteps=$STEPS eval_interval=$EVAL_INT num_evals=$NUM_EVALS \
  env.n_eval_envs=10 eval_dump_every=10 checkpoint_every_min=60 \
  train.tf32=true +log_train_stdout=true \
  steer.mode=fixed steer.k=0 steer.xT_inputs=actor_noise_critic \
  name=td100_fixed_k0_xtanc_s$SEED
