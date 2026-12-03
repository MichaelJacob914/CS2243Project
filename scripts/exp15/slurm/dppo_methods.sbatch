#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --output=logs/slurm/%x_%j.out
# Other RL methods from the DPPO repo (IDQL, DQL, ...) on DPPO's own transport policy, original configs except wandb
# off and train.n_train_itr=$ITR (~ITR x 160k env steps). Env: METHODS (e.g. "idql dql", one per process on one GPU),
# ITR. DPPO cannot resume: submit to a non-preemptible partition.
source scripts/exp15/slurm/env.sh
L=$EXP15_DPPO_LOG
cd $DPPO_REPO
for M in $METHODS; do
  PYTHONPATH=$PWD DPPO_WANDB_ENTITY=none $PY script/run.py --config-dir=cfg/robomimic/finetune/transport \
    --config-name=ft_${M}_diffusion_mlp wandb=null train.n_train_itr=$ITR logdir=$DPPO_OUT/transport_${M}_itr${ITR}_s42 \
    base_policy_path=$L/zoo/transport_pre_diffusion_mlp_ta8_td20/2024-07-08_11-18-59/checkpoint/state_8000.pt \
    normalization_path=$L/robomimic/transport/normalization.npz robomimic_env_cfg_path=cfg/robomimic/env_meta/transport.json \
    > $ROOT/logs/slurm/dppo_transport_${M}.log 2>&1 &
done
wait
