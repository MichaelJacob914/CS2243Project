# Cluster settings for the robomimic / D3IL (torch) side of the project on FASRC, account hankyang_lab.
#   source scripts/chain/env.sh          # paths + .venv
#   source scripts/chain/env.sh none     # paths only (used by the install script)
# Heavy files live under DATA_ROOT (netscratch); the checkout only holds symlinks to them:
#   .venv -> $DATA_ROOT/venvs/adsrl, dsrl/dppo/log -> $DATA_ROOT/dppo_log, logs/adsrl -> $DATA_ROOT/runs/$USER/adsrl
export ADSRL_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
export UV_PYTHON_INSTALL_DIR=$DATA_ROOT/python
export UV_CACHE_DIR=$DATA_ROOT/cache/$USER/uv
export RUNS_ROOT=$DATA_ROOT/runs/$USER
export PATH="$HOME/.local/bin:$PATH"     # uv, gdown
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=offline
unset DISPLAY
if [ "${1:-venv}" != none ]; then
    if [ -f "$ADSRL_ROOT/.venv/bin/activate" ]; then source "$ADSRL_ROOT/.venv/bin/activate"
    else echo "scripts/chain/env.sh: .venv not built yet (run scripts/chain/install_venv.sh)" >&2; fi
fi
