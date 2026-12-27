#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp37: scripts/exp37/image_dsrl_actor.py on one GPU for the steps in KS (exp32's env and reward models). A tiny
# smoke first (2 updates, 4 eval classes, k 0 and the last KS step), then the full run into OUT; EXTRA adds flags
# (e.g. "--trainer grad --classes_per_update 8"). Requeue-safe (a k
# with eval rows is skipped).
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
OUT=${OUT:-$SCRATCH/exp37_image_dsrl/pickscore}
run() {
  $PY scripts/exp37/image_dsrl_actor.py "$@" || {
    if [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
      echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
    exit 1; }
}
KS=${KS//:/,}  # sbatch --export splits values on commas, so KS arrives ":"-separated
run --out $OUT/smoke_${SLURM_JOB_ID} --ks 0,${KS##*,} --updates 2 --classes_per_update 2 --n_eval 4 --eval_batch 2 ${EXTRA:-}
run --out $OUT --ks $KS ${EXTRA:-}
