#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: SmolVLA critical windows (scripts/exp15/pi05_windows.py --model smolvla; same settings as the pi0.5 windows:
# 40 states, 6 rollout episodes, B 8 x C 16, then --authority_only for the Gaussian null) on the LIBERO-Plus suites in
# SUITES (space-separated), one after another on one GPU. Finished states are skipped on requeue.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
PY=$S/smolvla/.venv/bin/python
export HF_HOME=$S/smolvla/hf HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
OUT=$S/smolvla/exp36/windows; mkdir -p $OUT
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader)"
fail=0
for s in $SUITES; do
  $PY scripts/exp15/pi05_windows.py --model smolvla --suite $s --tasks 0 --out $OUT && \
  $PY scripts/exp15/pi05_windows.py --model smolvla --suite $s --tasks 0 --out $OUT --authority_only || fail=1
done
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
