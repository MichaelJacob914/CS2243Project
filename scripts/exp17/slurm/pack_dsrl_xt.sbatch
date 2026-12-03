#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp17 input-matched control for the gap study: fixed k0 DSRL whose actor also sees x_T
# (steer.xT_inputs=actor_noise_critic), the inputs every k>0 arm gets under xT_inputs=auto (auto gives k0 the state
# only). Same config as scripts/exp15/slurm/dsrl_arm.sbatch otherwise (kept unchanged there: running packs execute it).
# RUNS: ";"-separated "POLICY|SEED" (POLICY td20 or dp:<name>), one GPU each. Requeue-safe (resume=true, hourly
# checkpoints). Measured: td20 2M steps 6.3 h / 12.9 GB; DP transport_mh 2M steps ~16-20 h. Exits non-zero if any failed.
source scripts/exp15/slurm/env.sh
IFS=';' read -ra SPECS <<< "$RUNS"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r POL SD <<< "$spec"
  C="resume=true use_wandb=False wandb.mode=disabled seed=$SD log_dir=$RUNS_OUT train.total_timesteps=${STEPS:-2000000} \
 eval_interval=4000 eval_dump_every=10 checkpoint_every_min=60 env.n_eval_envs=10 num_evals=50 +log_train_stdout=true train.tf32=true"
  case $POL in
    dp:*) DP=${POL#dp:}; C="--config-name=dp_robomimic dp_name=$DP model.ddim_steps=8 $C"; TAG=${DP}_K8 ;;
    td20) C="--config-name=transport_td20 $C"; TAG=td20 ;;
    *) echo "unknown POLICY $POL"; exit 1 ;;
  esac
  echo "arm: policy=$POL k0 xT_inputs=actor_noise_critic seed=$SD"
  srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=6 --mem=${RUN_MEM:-48G} \
    $PY train_adsrl.py $C steer.mode=fixed steer.k=0 steer.xT_inputs=actor_noise_critic name=${TAG}_fixed_k0_xtanc_s$SD &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
