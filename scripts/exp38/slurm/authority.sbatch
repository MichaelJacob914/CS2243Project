#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 control-authority screen (scripts/exp38/control_authority.py): TASKS (";"-separated) in parallel on the job's
# one GPU, each running the lowfreq-z and the full-noise measure in turn. Resumable: finished (seed, chunk) states are
# skipped, so a requeue continues.
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
R=$S/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_enable_command_buffer= OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
mkdir -p logs/exp38
IFS=';' read -ra TS <<< "$TASKS"
pids=()
for T in "${TS[@]}"; do
  ( $R/venv-pi05-robocasa/bin/python scripts/exp38/control_authority.py --task $T --out $R/exp38/authority_$T && \
    $R/venv-pi05-robocasa/bin/python scripts/exp38/control_authority.py --task $T --w full \
      --out $R/exp38/authority_full_$T ) >> logs/exp38/authority_$T.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
