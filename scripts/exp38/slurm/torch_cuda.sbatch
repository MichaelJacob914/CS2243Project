#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp38: swap venv-pi05-robocasa's CPU torch 2.7.1 for the CUDA 12.6 build of the same version (--no-deps), so the DSRL
# SAC agent runs on the GPU (CPU SAC: 0.23 s per update, smoke 2026-12-21). CUDA libraries JAX already installed are
# reused (cublas/cudnn/cufft/cusolver/cusparse/nccl/nvrtc/runtime/cupti/nvjitlink 12.9, cuDNN 9.28: newer minors of the
# same majors); the ones torch needs that JAX lacks are added at torch 2.7.1+cu126's pinned versions.
set -euo pipefail
S=/n/netscratch/qianqian_lab/Lab/mgjacob
V=$S/exp33_robocasa/venv-pi05-robocasa
export UV_CACHE_DIR=$S/pi05/uv_cache UV_LINK_MODE=copy TMPDIR=/scratch/$USER-$SLURM_JOB_ID
mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
$S/pi05/uvbin/bin/uv pip install --python $V/bin/python --no-deps --reinstall "torch==2.7.1+cu126" \
  --index-url https://download.pytorch.org/whl/cu126
$S/pi05/uvbin/bin/uv pip install --python $V/bin/python --no-deps nvidia-curand-cu12==10.3.7.77 \
  nvidia-cusparselt-cu12==0.6.3 nvidia-nvtx-cu12==12.6.77 nvidia-cufile-cu12==1.11.1.6 triton==3.3.1
$V/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"
echo DONE
