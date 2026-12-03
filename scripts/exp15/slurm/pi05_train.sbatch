#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# DSRL on pi0.5 / LIBERO with Charles's exp12 recipe (exp_12_pi05_libero_2026-11-09.md) verbatim except the steering
# arm, the budget and, for several tasks, one shared agent (adsrl_pi0/env_multitask.py; the agent gets no task id).
# Env: SUITE (libero_90), TASKS ("14" single task, "14 28 77" multi-task), K (an int = fixed step k, or "ad" =
#      exp12 adaptive), SEED (0), STEPS (400000 per single task; 1200000 for 3 tasks), EVERY (50000; 150000 for 3
#      tasks), MAXW (wall hours before checkpoint-and-exit, below --time), NAME_TAG (suffix for test runs), EXTRA
#      (extra trainer flags), TASK_KS (multi-task: one fixed step per task, aligned with TASKS; K is then ignored),
#      RUNS_SUB (output folder under $PI05/adsrl_runs; default window_val / multitask).
# Study: L90 #14/#77 k0/k4/k6/k9 (seeds 0, 1 for k0/k6), L90 #28 k0/k6, L10 #8 k0/k7; multi-task 14+28+77 k0/k6/ad.
# Resumes from <logdir>/checkpoint (written at every eval). Retries a sporadic LIBERO worker SIGABRT at startup.
# Exclude MIG nodes (EGL rendering fails there).
source scripts/exp15/slurm/env.sh
source $PI05/.venv-pi05/bin/activate
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$PI05/jax_cache
SUITE=${SUITE:-libero_90}; SEED=${SEED:-0}; set -- $TASKS; T0=$1
if [ -n "${TASK_KS:-}" ]; then STEER="--steer.mode fixed --steer.k 0 --task_ks $TASK_KS"; ARM=kt${TASK_KS// /-}; KD=""
elif [ "$K" = ad ]; then STEER="--steer.mode adaptive --steer.rho 0.5 --hybrid.k_entropy_bias detach"; ARM=adaptive_rho0.5; KD=_kdetach
else STEER="--steer.mode fixed --steer.k $K"; ARM=k$K; KD=""; fi
if [ $# -gt 1 ]; then MT="--task_ids $TASKS"; TT=mt${TASKS// /-}; OUT=$PI05/adsrl_runs/${RUNS_SUB:-multitask}
else MT=""; TT=t$T0; OUT=$PI05/adsrl_runs/${RUNS_SUB:-window_val}; fi
name=pi05_${SUITE}_${TT}_qf10_${ARM}_xtfull_lf3_abase${KD}_b2.5_s${SEED}${NAME_TAG}  # same names as the study runs
ok=0
for attempt in 1 2 3; do
  python train_adsrl_pi0.py --model pi05 --suite $SUITE --task_id $T0 $MT --query_freq 10 $STEER \
    --steer.xt_layout full --steer.w_layout lowfreq --steer.n_modes 3 --steer.obs_extra abase --action_magnitude 2.5 \
    --seed $SEED --total_env_steps ${STEPS:-400000} --n_envs 12 --eval_every ${EVERY:-50000} --eval_det 1 --eval_at_start 1 \
    --max_wall_hours ${MAXW:-7.5} --logdir_root $OUT --name $name --use_wandb 0 $EXTRA && { ok=1; break; }
  echo "attempt $attempt failed; retrying"; sleep 20
done
[ $ok = 1 ] || { echo "all 3 attempts failed: $name"; exit 1; }  # surface the failure to the pack job / sacct
