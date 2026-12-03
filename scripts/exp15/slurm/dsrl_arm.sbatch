#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# One DSRL arm per GPU (the diffusion decode in every update makes runs GPU-bound; tf32 on). Charles's transport
# hyperparameters. Requeue-safe: resume=true + hourly checkpoints.
# Env: POLICY = dp:<Diffusion Policy checkpoint> (e.g. dp:tool_hang_ph_transformer, DDIM K=8, cfg dp_robomimic.yaml)
#               or td20 (DPPO's own transport mlp ta8 td20, K=20, cfg transport_td20.yaml);
#      ARM = k<k> | adaptive;  SEED (1);  STEPS (2000000).
# Study: tool_hang / transport_mh / square_mh transformers k0, k2 (rule), adaptive; td20 k0, k8 (rule), adaptive.
source scripts/exp15/slurm/env.sh
SEED=${SEED:-1}
C="resume=true use_wandb=False wandb.mode=disabled seed=$SEED log_dir=$RUNS_OUT train.total_timesteps=${STEPS:-2000000} \
 eval_interval=4000 eval_dump_every=10 checkpoint_every_min=60 env.n_eval_envs=10 num_evals=50 +log_train_stdout=true train.tf32=true"
case $POLICY in
  dp:*) DP=${POLICY#dp:}; C="--config-name=dp_robomimic dp_name=$DP model.ddim_steps=8 $C"; TAG=${DP}_K8 ;;
  td20) C="--config-name=transport_td20 $C"; TAG=td20 ;;
  *) echo "unknown POLICY $POLICY"; exit 1 ;;
esac
case $ARM in
  adaptive) $PY train_adsrl.py $C steer.mode=adaptive steer.rho=0.5 name=${TAG}_adaptive_s$SEED ;;
  k*) $PY train_adsrl.py $C steer.mode=fixed steer.k=${ARM#k} name=${TAG}_fixed_${ARM}_s$SEED ;;
esac
