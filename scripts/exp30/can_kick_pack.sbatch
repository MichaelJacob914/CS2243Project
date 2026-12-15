#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# Tight bounded control sweep on robomimic can (param=kick, xT_inputs=actor_noise_critic for ALL k).
# Under param=kick, w=0 is the EXACT base policy at every k (zero re-noising temperature confound),
# and xT_inputs=actor_noise_critic eliminates the x_T actor-input confound.
# Packs 4 runs (k in 0, 2, 4, 6) on 1 GPU. Requeue-safe (resume=true, hourly checkpoints).
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
source scripts/exp15/slurm/env.sh

BOUND_C=${1:?pass bound c e.g. 0.25 or 0.5}
SEED=${2:-1}
BASE_CKPT=$SCRATCH/dsrl-robot/log/robomimic-pretrain/can/can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/checkpoint/state_5000.pt
NORM_PATH=$SCRATCH/dsrl-robot/log/robomimic/can/normalization.npz
OUT_DIR=$SCRATCH/exp30_can_kick_bounds

echo "can tight-bound kick sweep | c=$BOUND_C seed=$SEED"
pids=()
for K in 0 2 4 6; do
  $PY train_adsrl.py --config-name=can \
    resume=true use_wandb=False wandb.mode=disabled \
    seed=$SEED log_dir=$OUT_DIR \
    base_policy_path=$BASE_CKPT normalization_path=$NORM_PATH \
    train.total_timesteps=1000000 eval_interval=4000 num_evals=100 \
    env.n_eval_envs=5 eval_dump_every=10 checkpoint_every_min=60 \
    train.tf32=true +log_train_stdout=true \
    steer.mode=fixed steer.k=$K steer.param=kick steer.w_scale=$BOUND_C \
    steer.xT_inputs=actor_noise_critic \
    name=can_kick_c${BOUND_C}_k${K}_s${SEED} > logs/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_k${K}.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
