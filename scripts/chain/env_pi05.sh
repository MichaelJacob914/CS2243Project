# Cluster settings for the pi0.5 / LIBERO (JAX) side of the project on FASRC, account hankyang_lab.
#   source scripts/chain/env_pi05.sh          # paths + .venv-pi05
#   source scripts/chain/env_pi05.sh none     # paths only (used by the install job)
# Everything heavy lives under DATA_ROOT (netscratch): venvs/pi05 (linked as .venv-pi05), src/{openpi_upstream,
# dsrl_pi0,LIBERO}, openpi_data (checkpoints), libero_config, runs/$USER/pi05.
export ADSRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
export UV_PYTHON_INSTALL_DIR=$DATA_ROOT/python
export RUNS_ROOT=$DATA_ROOT/runs/$USER
export PATH="$HOME/.local/bin:$PATH"     # uv
# adsrl_pi0.setup_env() only sets these when they are unset
export LIBERO_CONFIG_PATH=$DATA_ROOT/libero_config
export OPENPI_DATA_HOME=$DATA_ROOT/openpi_data
export JAX_COMPILATION_CACHE_DIR=$DATA_ROOT/cache/$USER/jax_pi05
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl XLA_PYTHON_CLIENT_PREALLOCATE=false TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
unset DISPLAY
if [ "${1:-venv}" != none ]; then
    if [ -f "$ADSRL_ROOT/.venv-pi05/bin/activate" ]; then source "$ADSRL_ROOT/.venv-pi05/bin/activate"
    else echo "scripts/chain/env_pi05.sh: .venv-pi05 not built yet (sbatch scripts/chain/install_pi05.sbatch)" >&2; fi
fi
