#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: LIBERO-Plus check (robot-init / camera perturbation survives set_init_state) then pi0.5 base screens
# (scripts/exp36/plus_screen.py) for each suite in SUITES, PER_LEVEL tasks per (category, level), one trial each.
# Rows are flushed every few batches and finished rows skipped, so a requeue continues.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
P=/n/netscratch/qianqian_lab/Lab/mgjacob/pi05
export OPENPI_DATA_HOME=$P/openpi_cache MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$P/jax_cache
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader)"
mkdir -p ${OUTDIR:-$P/exp36} logs/exp36
# LIBERO-Plus's env_wrapper needs wand + scikit-image (see adsrl_pi0/env_plus.py DEPS); exact pins, no deps (numpy,
# scipy, pillow, imageio, networkx come from the venv). libMagickWand-6.Q16 is a system library on the nodes.
flock $P/liberoplus_pydeps.lock bash -c "[ -d $P/liberoplus_pydeps/wand ] || UV_CACHE_DIR=$P/uv_cache \
  $P/uvbin/bin/uv pip install --python $P/.venv-pi05/bin/python --no-deps --target $P/liberoplus_pydeps \
  Wand==0.6.13 scikit-image==0.24.0 tifffile==2024.9.20 lazy_loader==0.4" || exit 1
# The check is deterministic: if it fails, stop (no requeue).
$P/.venv-pi05/bin/python scripts/exp36/plus_screen.py --check --suite libero_spatial >> logs/exp36/check${LOGTAG:-}.log 2>&1 || {
  tail -12 logs/exp36/check${LOGTAG:-}.log; exit 1; }
tail -12 logs/exp36/check${LOGTAG:-}.log
fail=0
for S in ${SUITES:-libero_spatial libero_10}; do
  $P/.venv-pi05/bin/python scripts/exp36/plus_screen.py --suite $S --per_level ${PER_LEVEL:-20} --n_envs 12 \
    --out ${OUTDIR:-$P/exp36}/screen_$S.csv >> logs/exp36/screen_${S}${LOGTAG:-}.log 2>&1 || fail=1
done
# Infrastructure (2026-12-20): EGL render aborts end jobs FAILED; rows are flushed, so requeue (at most 3 times).
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
