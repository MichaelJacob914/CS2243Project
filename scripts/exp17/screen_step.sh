#!/bin/bash
# exp17 LIBERO-PRO base screen, run as an extra step inside an existing allocation (srun --overlap).
# Args: SUITES (space-separated), EPISODES, N_ENVS, [TASKS (default 0..9)], [TAG]. Writes $PI05/exp17/screen_<suite><TAG>.csv.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
P=/n/netscratch/qianqian_lab/Lab/mgjacob/pi05
export OPENPI_DATA_HOME=$P/openpi_cache MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_COMPILATION_CACHE_DIR=$P/jax_cache
export XLA_FLAGS="--xla_gpu_enable_command_buffer= ${XLA_FLAGS:-}"  # no CUDA graphs: less memory when sharing a GPU
for S in $1; do
  $P/.venv-pi05/bin/python scripts/exp17/pro_base_eval.py --model pi05 --query_freq 10 --suite $S --tasks ${4:-0 1 2 3 4 5 6 7 8 9} \
    --episodes $2 --n_envs $3 --out $P/exp17/screen_$S${5:-}.csv 2>&1 | grep -E "^\{|Error|Traceback"
done
