#!/bin/bash
#SBATCH --job-name=dfm_venv
#SBATCH --account=hankyang_lab
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Python environment for sequence_dirichlet_fm/ (separate from the robot environments, which stay untouched).
#   sbatch sequence_dirichlet_fm/slurm/install_venv.sbatch        (from the repository root)
# We only import upstream's network (model/dna_models.py) and flow utilities (utils/flow_utils.py), so the
# environment is torch + numpy/scipy + plotting; pytorch-lightning is there because the released checkpoints
# are Lightning checkpoints. torch 2.4.1 + CUDA 12.1 runs on A100 / H100 / H200 (not on Blackwell cards).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
export UV_PYTHON_INSTALL_DIR=$DATA_ROOT/python
export UV_CACHE_DIR=/tmp/$USER/uv_cache_$SLURM_JOB_ID
export UV_LINK_MODE=copy
export PATH="$HOME/.local/bin:$PATH"
V=$DATA_ROOT/venvs/seq
uv venv --python 3.11 "$V"
uv pip install --python "$V/bin/python" \
    --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match \
    "torch==2.4.1+cu121" "numpy==1.26.4" "scipy==1.13.1" "pandas==2.2.3" "matplotlib==3.9.2" "pyyaml==6.0.2" \
    "pytorch-lightning==2.4.0" "tqdm"
"$V/bin/python" -I -c "import torch, numpy, scipy, pytorch_lightning as pl; print('torch', torch.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'pl', pl.__version__)"
uv pip freeze --python "$V/bin/python" > sequence_dirichlet_fm/requirements-lock-seq.txt
rm -rf "$UV_CACHE_DIR"
# files older than 60 days would be at risk at the next scratch sweep: count them (report only, nothing is changed)
echo "files older than 60 days in the venv: $(find "$V" -type f -mtime +60 | wc -l)"
echo "INSTALL_OK"
