#!/bin/bash
# exp38 factor probes F1 (noise schedule: K=5/20) and F2 (empty prompt), run as an overlap step in a running steering job;
# sequential (one probe process at a time): two parallel probes next to two training runs OOMed the GPU on 2026-12-23.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob; R=$S/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_enable_command_buffer= OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
export TMPDIR=/scratch/$USER-factor-$$; mkdir -p $TMPDIR
PY=$R/venv-pi05-robocasa/bin/python
for T in PickPlaceToasterToCounter OpenStandMixerHead; do
  ( $PY scripts/exp38/control_authority.py --probe_batch 16 --task $T --num_steps 5 --out $R/exp38/authority_K5_$T && \
    $PY scripts/exp38/control_authority.py --probe_batch 16 --task $T --num_steps 20 --out $R/exp38/authority_K20_$T && \
    $PY scripts/exp38/control_authority.py --probe_batch 16 --task $T --no_prompt --out $R/exp38/authority_noprompt_$T ) \
    >> logs/exp38/factor_$T.log 2>&1
done
rm -rf $TMPDIR
