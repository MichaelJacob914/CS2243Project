#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/%x_%j.out
# Which denoising steps should weight fine-tuning change? Official DPPO PPO (irom-princeton/dppo @ cc7234a + 
# dppo_ft_denoising_offset.patch) on DPPO's own robomimic policy, original config except: fine-tune DDPM steps
# t in [OFF, OFF + TDF) (t = 0 is the last, cleanest step; OFF = 0 is DPPO's default) and wandb off. Seed 42.
# Env: TASK = transport (mlp ta8 td20, state_8000) | can (ta4 td20, state_5000) | square (ta4 td20, state_8000);
#      TDF (10; 20 = all steps), OFF (0 late, 5 middle, 10 early).
# DPPO cannot resume: submit to a non-preemptible partition (no --requeue).
source scripts/exp15/slurm/env.sh
L=$EXP15_DPPO_LOG
case $TASK in
  transport) CK=$L/zoo/transport_pre_diffusion_mlp_ta8_td20/2024-07-08_11-18-59/checkpoint/state_8000.pt ;;
  can) CK=$L/zoo/can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/checkpoint/state_5000.pt ;;
  square) CK=$L/zoo/square_pre_diffusion_mlp_ta4_td20/2024-07-10_01-46-16/checkpoint/state_8000.pt ;;
  *) echo "unknown TASK $TASK"; exit 1 ;;
esac
cd $DPPO_REPO
PYTHONPATH=$PWD DPPO_WANDB_ENTITY=none $PY script/run.py --config-dir=cfg/robomimic/finetune/$TASK \
  --config-name=ft_ppo_diffusion_mlp wandb=null ft_denoising_steps=${TDF:-10} +model.ft_denoising_offset=${OFF:-0} \
  logdir=$DPPO_OUT/${TASK}_tdf${TDF:-10}_off${OFF:-0}_s42 base_policy_path=$CK \
  normalization_path=$L/robomimic/$TASK/normalization.npz robomimic_env_cfg_path=cfg/robomimic/env_meta/$TASK.json
