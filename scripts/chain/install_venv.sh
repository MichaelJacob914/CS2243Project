#!/bin/bash
# Build the robomimic venv (Python 3.9, versions from requirements-lock.txt) under DATA_ROOT and link it as .venv.
# Applies the four fixes recorded in exp_0_setup_pilot_2026-11-03.md. Safe to rerun.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh" none
cd "$ADSRL_ROOT"
VENV=$DATA_ROOT/venvs/adsrl
mkdir -p "$DATA_ROOT/venvs" "$UV_CACHE_DIR" "$RUNS_ROOT/adsrl" "$DATA_ROOT/dppo_log"
[ -d "$VENV" ] || uv venv "$VENV" --python 3.9
ln -sfn "$VENV" .venv
[ -e logs/adsrl ] || ln -sfn "$RUNS_ROOT/adsrl" logs/adsrl
[ -e dsrl/dppo/log ] || ln -sfn "$DATA_ROOT/dppo_log" dsrl/dppo/log
source .venv/bin/activate
# the lock file's two editable installs point at the original author's checkout
LOCK=$DATA_ROOT/cache/$USER/requirements-lock.local.txt
sed "s#file:///n/holylfs06/LABS/olveczky_lab/Users/charleszhang/CS2243Project#file://$ADSRL_ROOT#" requirements-lock.txt > "$LOCK"
grep -n "^-e" "$LOCK"
# egl-probe builds with cmake and must see the venv's cmake (fix 1)
uv pip install "cmake==4.4.4" "setuptools==69.5.1" "wheel==0.48.0" "cython==0.29.37"
grep -v "^-e" "$LOCK" > "$LOCK.pinned"
CMAKE_POLICY_VERSION_MINIMUM=3.5 uv pip install -r "$LOCK.pinned" \
    --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match \
    --no-build-isolation-package egl-probe
# The two editable installs (dppo, the stable-baselines3 fork) are built with a node-local uv cache: setuptools
# removes its build directory at the end, and that rmtree fails on netscratch (Lustre: "Directory not empty").
UV_CACHE_DIR=/tmp/uv-cache-$USER UV_LINK_MODE=copy uv pip install --no-deps -e dsrl/dppo -e dsrl/stable-baselines3
# robomimic imports mujoco_py only for an exception class (fix 3)
echo "$ADSRL_ROOT/stubs" > "$VENV/lib/python3.9/site-packages/adsrl_stubs.pth"
# (MUJOCO_GL=egl makes "import mujoco" fail on nodes without a GPU, e.g. login nodes)
env -u MUJOCO_GL -u PYOPENGL_PLATFORM python -c "import torch, numpy, mujoco, hydra, stable_baselines3, gym; print('torch', torch.__version__, 'numpy', numpy.__version__, 'mujoco', mujoco.__version__, 'sb3', stable_baselines3.__version__)"
# One-time date fix for what this script just placed on netscratch (purge = files older than 90 days). Only the new
# venv and the Python 3.9 interpreter: files that were already there (e.g. the 3.11 interpreter) must not be re-dated.
today=$(date +%F)
for d in "$VENV" "$UV_PYTHON_INSTALL_DIR"/cpython-3.9*; do
    find "$d" ! -newermt "$today" -exec touch -h {} +
    echo "$d: old-dated left: $(find "$d" ! -newermt "$today" | wc -l)"
done
echo INSTALL_OK
