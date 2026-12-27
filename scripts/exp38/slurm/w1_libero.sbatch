#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 W1-LIBERO: the noise-level vs chain-fraction test (W1) on a second policy, pi0.5 LIBERO (openpi pi05_libero).
# Exactly P-C's uniform protocol (uniform_authority.sbatch: lowfreq z, exec_dsrl 10, B 8 x C 16, 40 states, same seeds,
# same six settings), with the probe sampler on the shifted grid (--shift 3). Rollouts stay on the uniform grid.
# Resume-safe per state. Analysis is a separate CPU job (scripts/exp38/w1_libero_summary.py).
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
PI05=$S/pi05
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader)"
P="$PI05/.venv-pi05/bin/python scripts/exp15/pi05_windows.py --w lowfreq --exec_dsrl 10 --shift 3.0 --out $PI05/exp38_uniform/lowfreq_shift3"
$P --suite libero_90 --tasks 14 28 77 && $P --suite libero_10 --tasks 8 && \
  $P --suite plus:obj_r324 --tasks 0 && $P --suite plus:goal_c296 --tasks 0
rc=$?
echo "done rc=$rc"
exit $rc
