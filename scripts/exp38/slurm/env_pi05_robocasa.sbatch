#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 (month plan R3): a venv for pi0.5 on RoboCasa365. It is the pi0.5 LIBERO venv's lock (JAX 0.5.3, upstream openpi
# whose models/pi0.py is byte-identical to the robocasa-benchmark fork's, jaxrl2 for the DSRL agent), without LIBERO and
# robosuite 1.4.1. RoboCasa's robosuite fork (@5ce6643) and robocasa (@8471065) are put on sys.path by a .pth file, from
# the sources and kitchen assets exp33 already fetched: no copy, and no editable build (setuptools scans robocasa's 10 GB
# of assets; exp33 job 2934544 timed out there). numpy is 2.2.5 (robocasa asserts it at import).
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
R=$S/exp33_robocasa
P=$S/pi05
V=$R/venv-pi05-robocasa
export UV_CACHE_DIR=$P/uv_cache UV_LINK_MODE=copy TMPDIR=/scratch/$USER-$SLURM_JOB_ID
mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
[ -x $V/bin/python ] || $P/uvbin/bin/uv venv --python /n/home12/mgjacob/.local/share/uv/python/cpython-3.11.11-linux-x86_64-gnu/bin/python3.11 $V
grep -v -i "robosuite==\|dsrl_pi0/LIBERO\|^libero" $P/requirements-lock-pi05.txt > $TMPDIR/lock.txt
# The lock is a full freeze of a working venv: install it exactly, without re-resolving (openpi's lerobot dependency
# is unsatisfiable on this host; the pi0.5 venv dropped it with scripts/pi05/overrides.txt).
$P/uvbin/bin/uv pip install --python $V/bin/python --no-deps -r $TMPDIR/lock.txt \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
# robocasa / robosuite runtime deps that the pi0.5 lock lacks (versions as in venv-gr00t where it has them)
$P/uvbin/bin/uv pip install --python $V/bin/python --no-deps lxml hidapi pynput python-xlib pygame termcolor tqdm imageio pyyaml \
  gymnasium==1.0.0 Farama-Notifications==0.0.6 qpsolvers==4.13.0 quadprog
# robocasa asserts numpy == 2.2.5 at import (JAX 0.5.3, flax, torch 2.7 support numpy 2)
$P/uvbin/bin/uv pip install --python $V/bin/python --no-deps numpy==2.2.5
SP=$V/lib/python3.11/site-packages
printf "%s\n%s\n" $R/src/robosuite $R/src/robocasa > $SP/robocasa_src.pth
$P/uvbin/bin/uv pip freeze --python $V/bin/python > $R/venv-pi05-robocasa.freeze.txt
$V/bin/python - <<'PY'
import jax, numpy, mujoco, robosuite, robocasa, openpi, jaxrl2
from openpi.models import pi0_config
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
print("versions jax", jax.__version__, "numpy", numpy.__version__, "mujoco", mujoco.__version__,
      "robosuite", robosuite.__file__, "robocasa", robocasa.__file__)
print("atomic_seen", len(TASK_SET_REGISTRY["atomic_seen"]))
PY
echo DONE
