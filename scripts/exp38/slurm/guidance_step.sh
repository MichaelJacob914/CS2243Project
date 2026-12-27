#!/bin/bash
# exp38 Q5: scripts/exp38/robocasa_guidance.py with the given arguments, run as an overlap step in a running steering job
# (srun --overlap --jobid=<job> bash scripts/exp38/slurm/guidance_step.sh <args>). Environment as in train.sbatch.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob; R=$S/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_enable_command_buffer= OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
export TMPDIR=/scratch/$USER-guid-$$; mkdir -p $TMPDIR
$R/venv-pi05-robocasa/bin/python scripts/exp38/robocasa_guidance.py "$@"
rc=$?
rm -rf $TMPDIR
exit $rc
