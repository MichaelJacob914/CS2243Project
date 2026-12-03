#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp19: CPU timing of pi0.5 guided sampling (scripts/exp19/cpu_timing.py --load), JAX on CPU.
source scripts/exp15/slurm/env.sh
source $PI05/.venv-pi05/bin/activate
export OPENPI_DATA_HOME=$PI05/openpi_cache JAX_PLATFORMS=cpu XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=$SLURM_CPUS_PER_TASK"
lscpu | grep -E "Model name|^CPU\(s\)"
python scripts/exp19/cpu_timing.py --load $PI05/exp19/cpu_obs.pkl
