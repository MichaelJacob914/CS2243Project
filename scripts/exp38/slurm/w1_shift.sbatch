#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 W1: is the pi0.5 steering window a noise LEVEL or a chain FRACTION? A uniform Euler grid cannot tell them
# apart (t = 1 - k/K), so this probes control authority under a SHIFTED time grid (scripts/exp38/w1_gate.py,
# scripts/exp38/control_authority.py --shift). Prediction and decision rule: exp_38_pi05_robocasa_2026-12-21.md,
# 2026-12-26 12:10. The gate runs first and the probes only run if it passes. TASKS is ";"-separated; SHIFT default 3.
# Resumable: finished (seed, chunk) states are skipped, so a requeue continues.
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
R=$S/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_enable_command_buffer= OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
mkdir -p logs/exp38
PY=$R/venv-pi05-robocasa/bin/python
SHIFT=${SHIFT:-3.0}
TAG=${TAG:-shift3}
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader) shift $SHIFT"
IFS=';' read -ra TS <<< "$TASKS"

if [ ! -f logs/exp38/w1_gate.pass ]; then
  $PY scripts/exp38/w1_gate.py "${TS[0]}" 2>&1 | tee -a logs/exp38/w1_gate.log
  [ "${PIPESTATUS[0]}" -eq 0 ] || { echo "GATE FAILED: no probe launched"; exit 1; }
  touch logs/exp38/w1_gate.pass
fi

fail=0
for T in "${TS[@]}"; do
  $PY scripts/exp38/control_authority.py --task "$T" --shift "$SHIFT" \
      --out "$R/exp38/authority_${TAG}_$T" >> "logs/exp38/authority_${TAG}_$T.log" 2>&1 || fail=1
  $PY scripts/exp38/control_authority.py --out "$R/exp38/authority_${TAG}_$T" --summarize \
      >> "logs/exp38/authority_${TAG}_$T.log" 2>&1
done
echo "done fail=$fail"
exit $fail
