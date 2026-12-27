#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp36 stage 2: base pi0.5 success of the chosen LIBERO-Plus variants (scripts/exp36/stage2_variants.json, seeded pick
# of level-5 tasks) over their 50 init states each (plus_screen.py mode tasks). Rows flushed, finished rows skipped.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
P=/n/netscratch/qianqian_lab/Lab/mgjacob/pi05
export OPENPI_DATA_HOME=$P/openpi_cache MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$P/jax_cache
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader)"
mkdir -p $P/exp36/v2 logs/exp36
fail=0
for S in libero_spatial libero_object libero_goal libero_10; do
  V=$($P/.venv-pi05/bin/python -c "import json; print(' '.join(json.load(open('scripts/exp36/stage2_variants.json'))['$S']))")
  $P/.venv-pi05/bin/python scripts/exp36/plus_screen.py --suite $S --variants $V --episodes 50 --n_envs 12 \
    --out $P/exp36/v2/stage2_$S.csv >> logs/exp36/stage2_$S.log 2>&1 || fail=1
done
# Infrastructure (2026-12-20): EGL render aborts end jobs FAILED; rows are flushed, so requeue (at most 3 times).
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
