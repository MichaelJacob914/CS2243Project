#!/bin/bash
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp19: run pi0.5 python commands, one GPU each, in one packed job. CMDS: "#"-separated commands (each a python
# script with its arguments, run from the repo root in the pi0.5 venv), or CMDS_FILE holding that string;
# RUN_MEM / RUN_CPUS per command.
# pi05_guidance.py skips finished conditions, so a requeued job continues. Exits non-zero if any command failed.
source scripts/exp15/slurm/env.sh
source $PI05/.venv-pi05/bin/activate
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_enable_command_buffer= JAX_COMPILATION_CACHE_DIR=$PI05/jax_cache
mkdir -p logs/exp19
[ -n "$CMDS_FILE" ] && CMDS=$(cat $CMDS_FILE)
IFS='#' read -ra LIST <<< "$CMDS"
# Each command is retried up to 3 times: robosuite's EGL rendering occasionally aborts a simulator worker
# (exit -6, seen in exp15 and exp19); the runners resume from their saved (condition, task) rows.
for i in "${!LIST[@]}"; do
  (for attempt in 1 2 3; do
     srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=${RUN_CPUS:-8} --mem=${RUN_MEM:-80G} \
       bash -c "python ${LIST[$i]}" >> logs/exp19/${SLURM_JOB_NAME}_$i.log 2>&1 && exit 0
     echo "attempt $attempt failed: ${LIST[$i]}" >> logs/exp19/${SLURM_JOB_NAME}_$i.log
   done; exit 1) &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
