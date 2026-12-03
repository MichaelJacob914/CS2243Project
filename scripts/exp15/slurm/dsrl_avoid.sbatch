#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# DSRL on D3IL Avoid m1 (DPPO's policy, DDIM K=8; window midpoint 4.19 -> rule k* = 3): fixed k in $KS (default
# 0 2 3 4 6) and adaptive rho .5, all on one GPU (sim-bound: ~4.5 env steps/s per core, so ask for 16 cores).
# Seed $SEED (1), $STEPS env steps (200k), eval every 8k env steps. Requeue-safe: resume=true + 20-min checkpoints.
source scripts/exp15/slurm/env.sh
C="--config-name=avoid_m1 resume=true use_wandb=False wandb.mode=disabled log_dir=$RUNS_OUT seed=${SEED:-1} \
 train.total_timesteps=${STEPS:-200000} num_evals=50 eval_dump_every=5 checkpoint_every_min=20 +log_train_stdout=true"
for k in ${KS:-0 2 3 4 6}; do
  $PY_D3IL train_adsrl.py $C steer.mode=fixed steer.k=$k name=fixed_k${k}_s${SEED:-1} >> logs/slurm/avoid_k${k}.log 2>&1 &
done
$PY_D3IL train_adsrl.py $C steer.mode=adaptive steer.rho=0.5 name=adaptive_rho0.5_s${SEED:-1} >> logs/slurm/avoid_adaptive.log 2>&1 &
wait
