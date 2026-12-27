#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: DSRL on SmolVLA (train_adsrl_pi0.py --model smolvla) with the pi0.5 exp17 recipe (fixed k, full x_T obs,
# lowfreq 3 modes, a_base obs, magnitude 2.5, query_freq 10, 12 envs, evals every 50k, stoch + det). TASK (plus:<name>),
# K, SEED, STEPS (400000), EVERY (50000), EXTRA (extra flags, e.g. the smoke settings). Resumes from its checkpoint.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
PY=$S/smolvla/.venv/bin/python
export HF_HOME=$S/smolvla/hf HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$S/smolvla/pypath XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1 JAX_COMPILATION_CACHE_DIR=$S/smolvla/jax_cache
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader)"
name=smolvla_${TASK}_t0_qf10_k${K}_xtfull_lf3_abase_b2.5_s${SEED:-0}${NAME_TAG:-}
$PY train_adsrl_pi0.py --model smolvla --suite $TASK --task_id 0 --query_freq 10 --steer.mode fixed --steer.k $K \
  --steer.xt_layout full --steer.w_layout lowfreq --steer.n_modes 3 --steer.obs_extra abase --action_magnitude 2.5 \
  --seed ${SEED:-0} --total_env_steps ${STEPS:-400000} --n_envs 12 --eval_every ${EVERY:-50000} --eval_det 1 \
  --eval_at_start 1 --max_wall_hours ${MAXW:-7.5} --logdir_root $S/smolvla/adsrl_runs/${RUNS_SUB:-exp36} --name $name \
  --use_wandb 0 --ckpt_every 10000 $EXTRA
fail=$?
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
