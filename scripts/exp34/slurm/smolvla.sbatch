#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp34 on SmolVLA (agenda item 4): scripts/exp34/cond_vs_noise_smolvla.py. A one-state actions smoke, then the actions
# run (10 LIBERO-Object tasks x inits 0-2, M 16, R 4), then rollouts (vague / instr x 10 tasks x inits 0-9 x 2 reps).
# Every stage skips finished rows, so a requeue continues.
set -e
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
PY=$S/smolvla/.venv/bin/python
export HF_HOME=$S/smolvla/hf HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$S/smolvla/pypath PYTHONUNBUFFERED=1
OUT=$S/smolvla/exp34
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader)"
run() {
  $PY scripts/exp34/cond_vs_noise_smolvla.py "$@" || {
    if [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
      echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
    exit 1; }
}
run --mode actions --out $OUT/smoke --tasks 0 --init_hi 1
run --mode actions --out $OUT
run --mode rollout --out $OUT --init_hi 10 --n_envs 8
