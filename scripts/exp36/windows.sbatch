#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: pi0.5 critical windows (scripts/exp15/pi05_windows.py, exp15/16/17 settings: 40 states, 6 rollout episodes,
# B 8 x C 16; then --authority_only for the Gaussian null) on LIBERO-Plus tasks, one GPU each. SUITES: ";"-separated
# make_vec_env suites (plus:<name> or plus:<base suite>:<variant>); the task id is unused for plus suites (0).
# Finished states are skipped on requeue. Measured (exp16, LIBERO): ~30 min per task for both passes.
source scripts/exp15/slurm/env.sh
export OPENPI_DATA_HOME=$PI05/openpi_cache PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
OUT=${OUT:-$PI05/exp36/windows}
mkdir -p $OUT
IFS=';' read -ra SETS <<< "$SUITES"
for s in "${SETS[@]}"; do
  srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=2 --mem=48G bash -c \
    "P='$PI05/.venv-pi05/bin/python scripts/exp15/pi05_windows.py --suite $s --tasks 0 --out $OUT'; \$P && \$P --authority_only" &
done
wait
