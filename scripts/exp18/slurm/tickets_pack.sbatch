#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp18: constant-noise tickets for pi0.5 on LIBERO-PRO (scripts/exp18/pi05_tickets.py), one steering step k per GPU.
# Env: SUITE, KS ("0 3 6 9"), SEARCH ("0 1 2 5 6 9"), EVAL ("0 1 2 3 4 5 6 7 8 9"), SEED (0), OUT_SUB (exp18/x03),
# ARGS (extra script flags), RUN_MEM (memory per run). Phases already written are skipped, so a requeued job resumes
# at phase granularity. The job exits non-zero if any run failed.
source scripts/exp15/slurm/env.sh
source $PI05/.venv-pi05/bin/activate
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero PYOPENGL_PLATFORM=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_enable_command_buffer= JAX_COMPILATION_CACHE_DIR=$PI05/jax_cache
mkdir -p logs/exp18
SEED=${SEED:-0}; OUT=$PI05/${OUT_SUB:-exp18/x03}
for K in ${KS:-0 3 6 9}; do
  srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=${RUN_MEM:-100G} \
    python scripts/exp18/pi05_tickets.py --suite $SUITE --search_tasks ${SEARCH:-0 1 2 5 6 9} \
      --eval_tasks ${EVAL:-0 1 2 3 4 5 6 7 8 9} --k $K --seed $SEED --out $OUT/k${K}_s${SEED} $ARGS \
    > logs/exp18/$(basename $OUT)_k${K}_s${SEED}.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
