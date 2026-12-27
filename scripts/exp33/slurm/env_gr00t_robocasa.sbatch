#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp33 step 2: one venv (python 3.10, isolated) with the robocasa-benchmark Isaac-GR00T fork (@9d7d7a9, its [base]
# extra: torch 2.5.1), flash-attn 2.7.1.post4 (prebuilt wheel), robosuite (@5ce6643) and robocasa (@8471065), then the
# robocasa macros + kitchen assets (~10 GB). GR00T's run_eval imports robocasa in the same process, hence one env.
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID PIP_CACHE_DIR=/scratch/$USER-$SLURM_JOB_ID/pip  # node-local: pip temp dirs on NFS fail (Errno 39)
mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
V=$R/venv-gr00t
[ -x $V/bin/python ] || /n/home12/mgjacob/.conda/envs/grasp-harvard/bin/python -m venv $V
P=$V/bin/python
# Editable installs of the four code packages, once: re-running them is slow (setuptools scans robocasa's 10 GB of assets
# inside the package; job 2934544 timed out there) and GR00T's re-install reverts numpy / opencv. Marker set after the
# first full pass (2918501). The pins and the cv2 fix below always run: they restore the versions robocasa needs.
if [ ! -f $R/.pkgs_done ]; then
$P -m pip install -q --upgrade pip
$P -m pip install -q -e "$R/src/Isaac-GR00T[base]"
$P -m pip install -q "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.1.post4/flash_attn-2.7.1.post4+cu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
$P -m pip install -q -e $R/src/robosuite
# robocasa's own pins minus lerobot==0.3.3 (needs rerun-sdk<0.23: pip finds no installable version on this host; lerobot
# is only used by robocasa's dataset-conversion scripts) and tianshou==0.4.10 (only bench_speed.py; GR00T pins 0.5.1).
$P -m pip install -q --no-deps -e $R/src/robocasa
touch $R/.pkgs_done
fi
$P -m pip install -q numpy==2.2.5 numba==0.61.2 scipy==1.15.3 mujoco==3.3.1 pygame Pillow opencv-python pyyaml pynput \
  tqdm termcolor imageio h5py lxml hidapi gymnasium
# GR00T's [base] extra pins opencv_python 4.8.0.74 (built for numpy 1.x: "_ARRAY_API not found" under numpy 2.2.5) next to
# opencv_python_headless 4.11.0.86; both own cv2/. Keep one cv2: opencv-python at the headless version (numpy-2 wheels).
$P -m pip uninstall -y -q opencv-python opencv-python-headless
$P -m pip install -q opencv-python==4.11.0.86
$P -m pip freeze > $R/venv-gr00t.freeze.txt
$P -m pip check || true   # report conflicts (robocasa pins numpy 2.2.5) without failing; the GPU smoke decides
[ -f $R/src/robocasa/robocasa/macros_private.py ] || $P -m robocasa.scripts.setup_macros  # it prompts to overwrite an existing file
# `yes` dies of SIGPIPE when the downloader exits, which pipefail turns into a failure: ignore yes's status only.
# The marker records a completed download (all 6 asset sets, 2026-12-16 job 2918501), so reruns skip the ~10 GB.
[ -f $R/.kitchen_assets_done ] || { (yes || true) | $P -m robocasa.scripts.download_kitchen_assets && touch $R/.kitchen_assets_done; }
$P - <<PY
import gr00t, robocasa, robosuite, numpy, torch, flash_attn, mujoco
from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
print("versions", numpy.__version__, torch.__version__, flash_attn.__version__, mujoco.__version__)
for k in ("atomic_seen", "composite_seen", "composite_unseen"):
    print(k, len(TASK_SET_REGISTRY.get(k, [])), TASK_SET_REGISTRY.get(k, [])[:4])
PY
du -sh $R/src/robocasa/robocasa/models/assets 2>/dev/null || true
echo DONE
