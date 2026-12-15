#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# Expanded control-bound sweep (w_scale in {2.0, 3.0}, i.e., [-2,2] and [-3,3])
# on robomimic transport td100, comparing k=0 vs k=5 with xT_inputs=actor_noise_critic
# matched across both k (zero actor-input confound). Requeue-safe (resume=true, hourly ckpts).
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
source scripts/exp15/slurm/env.sh

K=${1:?pass k e.g. 0 or 5}
W_SCALE=${2:?pass w_scale e.g. 2.0 or 3.0}
SEED=${3:-1}
STEPS=${4:-9000000}

BASE_CKPT=$SCRATCH/dsrl-robot/log/robomimic-pretrain/transport/transport_pre_diffusion_mlp_ta8_td100_ddim-100steps_size2048/2025-04-21_08-40-08_47/checkpoint/state_3000.pt
NORM_PATH=$SCRATCH/dsrl-robot/log/robomimic/transport/normalization.npz
OUT_DIR=$SCRATCH/exp30_td100_bounds

echo "td100 expanded bound | k=$K w_scale=$W_SCALE seed=$SEED steps=$STEPS"
$PY train_adsrl.py --config-name=transport \
  resume=true use_wandb=False wandb.mode=disabled \
  seed=$SEED log_dir=$OUT_DIR \
  base_policy_path=$BASE_CKPT normalization_path=$NORM_PATH \
  train.total_timesteps=$STEPS eval_interval=8000 num_evals=200 \
  env.n_eval_envs=10 eval_dump_every=10 checkpoint_every_min=60 \
  train.tf32=true +log_train_stdout=true \
  steer.mode=fixed steer.k=$K steer.w_scale=$W_SCALE \
  steer.xT_inputs=actor_noise_critic \
  name=td100_w${W_SCALE}_k${K}_xtanc_s${SEED}
