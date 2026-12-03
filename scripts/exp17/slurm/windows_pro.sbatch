#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp17: pi0.5 critical windows (then spread / Gaussian null, --authority_only) on LIBERO-PRO tasks, same settings as
# exp15/16 (scripts/exp15/pi05_windows.py: 40 states per task, 6 rollout episodes). SUITE (e.g.
# libero_object_temp_x0.3); TASK_SETS: ";"-separated task lists, one GPU each. Finished tasks are skipped on requeue.
# Measured (exp16): ~30 min per task for both passes.
source scripts/exp15/slurm/env.sh
export OPENPI_DATA_HOME=$PI05/openpi_cache PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
IFS=';' read -ra SETS <<< "$TASK_SETS"
for tasks in "${SETS[@]}"; do
  srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=2 --mem=48G bash -c \
    "P='$PI05/.venv-pi05/bin/python scripts/exp15/pi05_windows.py --suite $SUITE --tasks $tasks --out $PI05/windows'; \$P && \$P --authority_only" &
done
wait
