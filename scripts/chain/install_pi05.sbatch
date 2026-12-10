#!/bin/bash
#SBATCH --job-name=s5_install
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=shared,sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Build the pi0.5 LIBERO environment under DATA_ROOT, following scripts/pi05/install_venv_pi05.sh (which is tied to
# the original author's paths) with the package versions of requirements-lock-pi05.txt as constraints:
#   venvs/pi05 (Python 3.11, linked as .venv-pi05), src/openpi_upstream @215abfb and src/dsrl_pi0 @7f48937 (local
#   clones of the submodules in ~/CS2243Project, no network), the existing src/LIBERO, and the pi05_libero checkpoint.
# Safe to rerun.   sbatch scripts/chain/install_pi05.sbatch
set -euxo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env_pi05.sh none
MAIN=$HOME/CS2243Project
SRC=$DATA_ROOT/src; VENV=$DATA_ROOT/venvs/pi05
OPENPI_COMMIT=215abfb217dbac7d5f1273282331b9b1866c0479
DSRL_PI0_COMMIT=7f48937d4553e95244cd81c79236a3256df80597
export GIT_LFS_SKIP_SMUDGE=1 UV_LINK_MODE=copy
# node-local uv cache: editable builds remove their build directory at the end, and that rmtree fails on Lustre
export UV_CACHE_DIR=/tmp/uv-cache-$USER-$SLURM_JOB_ID
mkdir -p "$SRC" "$DATA_ROOT/venvs" "$JAX_COMPILATION_CACHE_DIR" "$RUNS_ROOT/pi05" "$DATA_ROOT/cache/$USER"

[ -d "$SRC/openpi_upstream/.git" ] || git clone -q --no-hardlinks "$MAIN/third_party/openpi" "$SRC/openpi_upstream"
git -C "$SRC/openpi_upstream" checkout -q "$OPENPI_COMMIT"
[ -d "$SRC/dsrl_pi0/.git" ] || git clone -q --no-hardlinks "$MAIN/dsrl_pi0" "$SRC/dsrl_pi0"
git -C "$SRC/dsrl_pi0" checkout -q "$DSRL_PI0_COMMIT"
[ -f "$SRC/LIBERO/setup.py" ]
[ -f "$LIBERO_CONFIG_PATH/config.yaml" ]

[ -d "$VENV" ] || uv venv "$VENV" --python 3.11
ln -sfn "$VENV" .venv-pi05
source "$VENV/bin/activate"
PINNED=$DATA_ROOT/cache/$USER/requirements-lock-pi05.pinned.txt
grep -v "^-e" requirements-lock-pi05.txt > "$PINNED"

# openpi pins torch==2.7.1; the CPU wheel is enough (LIBERO torch.load of init states; the model runs in JAX)
uv pip install "torch==2.7.1" --index-url https://download.pytorch.org/whl/cpu
uv pip install -e "$SRC/openpi_upstream" -e "$SRC/openpi_upstream/packages/openpi-client" \
    -e "$SRC/dsrl_pi0" -e "$SRC/LIBERO" \
    "distrax==0.1.5" "tensorflow-probability==0.25.0" "gym==0.26.2" matplotlib \
    "robosuite==1.4.1" "mujoco==3.3.1" "bddl==3.5.0" easydict future h5py pytest \
    -c "$PINNED" --override scripts/pi05/overrides.txt \
    --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# LIBERO has no top-level libero/__init__.py: put its repo root on sys.path
echo "$SRC/LIBERO" > "$VENV/lib/python3.11/site-packages/libero_root.pth"

uv pip freeze > "$DATA_ROOT/cache/$USER/requirements-freeze-pi05.txt"
# versions that differ from the lock (editable lines excluded); an empty diff means the same environment as exp12
diff <(grep -v "^-e" requirements-lock-pi05.txt | sort) <(grep -v "^-e" "$DATA_ROOT/cache/$USER/requirements-freeze-pi05.txt" | sort) \
    && echo "LOCK_MATCH" || echo "LOCK_DIFF (see lines above)"

# (MUJOCO_GL=egl makes "import mujoco" fail on nodes without a GPU)
env -u MUJOCO_GL -u PYOPENGL_PLATFORM python -c "import jax, flax, openpi, libero, robosuite, mujoco, jaxrl2, distrax; from openpi.training import config; c = config.get_config('pi05_libero'); print('jax', jax.__version__, 'flax', flax.__version__, 'mujoco', mujoco.__version__, c.model)"
env -u MUJOCO_GL -u PYOPENGL_PLATFORM python -c "import sys; sys.path.insert(0, '$PWD'); import adsrl_pi0.agent; print('adsrl_pi0.agent imports OK')"
env -u MUJOCO_GL -u PYOPENGL_PLATFORM python -c "from libero.libero import benchmark; s = benchmark.get_benchmark_dict()['libero_90'](); print('libero_90 tasks', s.n_tasks, '| task 14:', s.get_task(14).language)"

# pi0.5 LIBERO checkpoint (12.4 GB) where openpi's download cache expects it
python3 "$MAIN/scripts/download_ckpts.py" pi05_libero
du -sh "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero"

# One-time date fix for what this job just placed on netscratch (purge = files older than 90 days); only the new
# directories, nothing that was already there.
today=$(date +%F)
for d in "$VENV" "$SRC/openpi_upstream" "$SRC/dsrl_pi0" "$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero"; do
    find "$d" ! -newermt "$today" -exec touch -h {} +
    echo "$d: old-dated left: $(find "$d" ! -newermt "$today" | wc -l)"
done
echo INSTALL_OK
