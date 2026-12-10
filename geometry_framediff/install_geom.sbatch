#!/bin/bash
#SBATCH --job-name=geom_install
#SBATCH --account=hankyang_lab
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Builds $DATA_ROOT/venvs/geom (FrameDiff side: torch 2.4.0 cu121 + what the upstream model code imports) and
# precomputes the IGSO(3) tables the upstream rotation diffuser needs.   sbatch geometry_framediff/install_geom.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
export UV_PYTHON_INSTALL_DIR=$DATA_ROOT/python
export UV_CACHE_DIR=/tmp/$USER/uv_geom_$SLURM_JOB_ID          # node-local; nothing shared with other installs
export PATH="$HOME/.local/bin:$PATH"
VENV=$DATA_ROOT/venvs/geom
SENT=$DATA_ROOT/runs/$USER/geometry_framediff/install.done
mkdir -p "$(dirname "$SENT")"; rm -f "$SENT"
rc=0
if [ ! -x "$VENV/bin/python" ]; then
    uv venv --python 3.11 --python-preference only-managed "$VENV" || rc=1
fi
uv pip install --python "$VENV/bin/python" --link-mode copy \
    --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu121 \
    "torch==2.4.0+cu121" "numpy==1.26.4" "scipy==1.13.1" "omegaconf==2.3.0" "dm-tree==0.1.8" "biopython==1.84" \
    "ml-collections==0.1.1" "biotite==0.41.2" "tmtools==0.2.0" "matplotlib==3.9.2" || rc=1
"$VENV/bin/python" -I -c "import torch, numpy, scipy, omegaconf, tree, Bio, ml_collections, biotite, tmtools, matplotlib; print('IMPORT_OK', torch.__version__, numpy.__version__, biotite.__version__)" || rc=1
"$VENV/bin/python" -I geometry_framediff/fd.py --fd-root "$DATA_ROOT/src/se3_diffusion" \
    --cache "$DATA_ROOT/runs/$USER/geometry_framediff/igso3_cache" --selftest || rc=1
uv pip freeze --python "$VENV/bin/python" > geometry_framediff/requirements-lock-geom.txt
echo "files in the venv older than 30 days: $(find "$VENV" -type f -mtime +30 | wc -l)"
rm -rf "$UV_CACHE_DIR"
echo "exit $rc" > "$SENT"
echo "exit $rc"
exit $rc
