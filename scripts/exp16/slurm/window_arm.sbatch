#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp16 window-k arms: compute the steering step(s) from the measured pi0.5 windows of $TASKS (preregistered rule:
# k = floor(action-window midpoint) - 1; MODE=pertask -> one k per task (--task_ks), MODE=shared -> one k for all
# = floor(median of the tasks' midpoints) - 1), then run scripts/exp15/slurm/pi05_train.sbatch with it.
source scripts/exp15/slurm/env.sh
KS=$($PI05/.venv-pi05/bin/python - <<PY
import sys; sys.path.insert(0, "scripts/exp15")
import numpy as np, pi05_summarize as P
mids = [P.summarize_task("$PI05/windows/libero_90_%s" % t)["action"]["mid_median"] for t in "$TASKS".split()]
print("window midpoints", mids, file=sys.stderr)
print(" ".join(str(int(np.floor(m)) - 1) for m in mids) if "$MODE" == "pertask" else int(np.floor(np.median(mids))) - 1)
PY
) || exit 1
echo "MODE=$MODE TASKS=$TASKS -> k: $KS"
if [ "$MODE" = pertask ]; then export TASK_KS="$KS"; else export K="$KS"; fi
bash scripts/exp15/slurm/pi05_train.sbatch
