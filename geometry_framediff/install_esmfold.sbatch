#!/bin/bash
#SBATCH --job-name=geom_esmfold_install
#SBATCH --account=hankyang_lab
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Adds the ESMFold fold-back model to $DATA_ROOT/venvs/geom for the designability check
# (geometry_framediff/designability.py) and pre-downloads the weights so the GPU job never waits on the network.
#
# Route: HuggingFace transformers EsmForProteinFolding, NOT fair-esm. transformers vendors its own openfold port
# (transformers.models.esm.openfold_utils), so nothing has to be built against the clone's openfold.
# The pinned lock is passed as constraints so torch 2.4.0+cu121 / numpy 1.26.4 cannot be bumped.
#
#   sbatch geometry_framediff/install_esmfold.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
export UV_PYTHON_INSTALL_DIR=$DATA_ROOT/python
export UV_CACHE_DIR=/tmp/$USER/uv_esmfold_$SLURM_JOB_ID          # node-local; Lustre rmtree fails
export HF_HOME=$DATA_ROOT/hf                                      # weights on netscratch, never in $HOME
export PATH="$HOME/.local/bin:$PATH"
VENV=$DATA_ROOT/venvs/geom
LOCK=geometry_framediff/requirements-lock-geom.txt
SENT=$DATA_ROOT/runs/$USER/geometry_framediff/esmfold_install.done
mkdir -p "$(dirname "$SENT")" "$HF_HOME" "/tmp/$USER"; rm -f "$SENT"      # /tmp is node-local: create it here
rc=0

# constraints = the existing lock minus the packages we are adding, so uv cannot move torch/numpy/scipy
CONS=/tmp/$USER/geom_constraints_$SLURM_JOB_ID.txt
grep -v -i -E '^(transformers|accelerate|tokenizers|safetensors|huggingface-hub|regex|requests|pyyaml|filelock|tqdm|packaging|typing-extensions|fsspec)==' "$LOCK" > "$CONS"
uv pip install --python "$VENV/bin/python" --link-mode copy -c "$CONS" \
    "transformers==4.46.3" "accelerate==1.1.1" || rc=1

"$VENV/bin/python" -I -c "
import torch, numpy, transformers
from transformers import AutoTokenizer, EsmForProteinFolding
print('IMPORT_OK transformers', transformers.__version__, 'torch', torch.__version__, 'numpy', numpy.__version__)
assert torch.__version__.startswith('2.4.0'), torch.__version__
assert numpy.__version__.startswith('1.26'), numpy.__version__
" || rc=1

# pre-download the weights (CPU, no GPU needed) and fold one short sequence to prove the path works end to end
"$VENV/bin/python" -I -c "
import torch
from transformers import AutoTokenizer, EsmForProteinFolding
tok = AutoTokenizer.from_pretrained('facebook/esmfold_v1')
m = EsmForProteinFolding.from_pretrained('facebook/esmfold_v1', low_cpu_mem_usage=True).eval()
n = sum(p.numel() for p in m.parameters())
seq = 'MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKA'
with torch.no_grad():
    out = m(**tok([seq], return_tensors='pt', add_special_tokens=False))
pos = out['positions'][-1, 0]            # (L, 14, 3) last recycle
print('FOLD_OK params', n, 'positions', tuple(pos.shape), 'plddt', float(out['plddt'][0, :, 1].mean()))
assert pos.shape[0] == len(seq), pos.shape
" || rc=1

uv pip freeze --python "$VENV/bin/python" > geometry_framediff/requirements-lock-geom-esmfold.txt
echo "HF cache size: $(du -sh "$HF_HOME" 2>/dev/null | cut -f1)"
rm -rf "$UV_CACHE_DIR" "$CONS"
echo "exit $rc" > "$SENT"
echo "exit $rc"
exit $rc
