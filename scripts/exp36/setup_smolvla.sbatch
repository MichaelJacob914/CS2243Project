#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp36 (agenda item 3): SmolVLA venv for LIBERO-Plus. Python 3.11 (the pi0.5 venv's, so LIBERO-Plus's extra deps in
# liberoplus_pydeps match), lerobot 0.4.2 (first releases with the policy pre/post-processor files that
# HuggingFaceVLA/smolvla_libero ships; < 2.8 torch), LIBERO's simulator pins copied from requirements-lock-pi05.txt
# (no hf-libero: the env comes from the LIBERO-Plus clone through adsrl_pi0/env_plus.py). Then downloads the policy
# and its VLM into HF_HOME on scratch and runs a CPU import / load check.
set -e
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
P=$S/pi05
V=$S/smolvla/.venv
export UV_CACHE_DIR=$P/uv_cache HF_HOME=$S/smolvla/hf
mkdir -p $S/smolvla
[ -x $V/bin/python ] || $P/uvbin/bin/uv venv --python /n/home12/mgjacob/.local/share/uv/python/cpython-3.11.11-linux-x86_64-gnu/bin/python3.11 $V
$P/uvbin/bin/uv pip install --python $V/bin/python "lerobot[smolvla]==0.4.2" \
  robosuite==1.4.1 mujoco==3.3.1 bddl==3.5.0 easydict==1.14 gym==0.26.2 future==1.0.0 h5py==3.16.0 \
  imageio==2.38.2 matplotlib termcolor==3.3.0 cloudpickle==3.1.3 pyopengl==3.1.10
$V/bin/python -c "import torch, lerobot, transformers, robosuite, mujoco; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'lerobot', lerobot.__version__, 'transformers', transformers.__version__, 'robosuite', robosuite.__version__, 'mujoco', mujoco.__version__)"
$V/bin/python - <<'EOF'
import time
from huggingface_hub import snapshot_download
for repo in ("HuggingFaceVLA/smolvla_libero", "HuggingFaceTB/SmolVLM2-500M-Instruct"):
    print(repo, snapshot_download(repo), flush=True)
t = time.time()
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
pol = SmolVLAPolicy.from_pretrained("HuggingFaceVLA/smolvla_libero")
pol.to("cpu").eval()
print("loaded SmolVLA in %.0fs, %.0fM params, chunk %d, flow steps %d" % (
    time.time() - t, sum(p.numel() for p in pol.parameters()) / 1e6, pol.config.chunk_size, pol.config.num_steps))
import inspect
print("sample_actions signature:", inspect.signature(pol.model.sample_actions))
EOF
# LIBERO-Plus env import with this venv (MuJoCo EGL not needed for the import)
MUJOCO_GL=egl $V/bin/python -c "
import sys; sys.path.insert(0, '.')
from adsrl_pi0.env_plus import import_plus
print('LIBERO-Plus import OK', import_plus())"
echo SETUP_OK
