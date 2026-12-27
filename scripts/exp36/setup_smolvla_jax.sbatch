#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: add the DSRL agent stack (JAX + DSRL-pi0's jaxrl2, as in the pi0.5 venv) to the SmolVLA venv, so that
# train_adsrl_pi0.py --model smolvla runs (SmolVLA in torch, the SAC agent in JAX, as pi0.5's). Pins copied from
# requirements-lock-pi05.txt; jaxrl2 itself is the pi0.5 venv's editable source, exposed by a symlink dir on
# PYTHONPATH ($S/smolvla/pypath). Then an import check (CPU; the GPU check is the smoke job).
set -e
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
P=$S/pi05
V=$S/smolvla/.venv
export UV_CACHE_DIR=$P/uv_cache
$P/uvbin/bin/uv pip install --python $V/bin/python "jax[cuda12]==0.5.3" flax==0.10.2 optax==0.2.9 distrax==0.1.5 \
  tensorflow-probability==0.25.0 chex==0.1.90 ml-collections==1.0.0 dm-tree==0.1.10 wandb==0.31.2 einops==0.8.2 \
  orbax-checkpoint==0.11.13
mkdir -p $S/smolvla/pypath
ln -sfn $P/dsrl_pi0/jaxrl2 $S/smolvla/pypath/jaxrl2
PYTHONPATH=$S/smolvla/pypath $V/bin/python -c "
import torch, jax, flax, optax, distrax, jaxrl2
from jaxrl2.agents.pixel_sac.pixel_sac_learner import PixelSACLearner
import lerobot
print('torch', torch.__version__, torch.version.cuda, 'jax', jax.__version__, 'flax', flax.__version__, 'lerobot', lerobot.__version__)"
$P/uvbin/bin/uv pip list --python $V/bin/python 2>/dev/null | grep -iE "^(torch|nvidia-cudnn|nvidia-cublas|jax|numpy) "
echo SETUP_JAX_OK
