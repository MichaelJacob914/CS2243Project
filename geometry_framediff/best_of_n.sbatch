#!/bin/bash
#SBATCH --job-name=geom_bon
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Best-of-N steering on FrameDiff (geometry_framediff/best_of_n.py).
#   sbatch --job-name=geom_bon_s0 geometry_framediff/best_of_n.sbatch 0
#   DRY=1 sbatch --job-name=geom_bon_dry --time=00:20:00 geometry_framediff/best_of_n.sbatch 0
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
SEED=${1:-0}
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
OUT=$RAW/best_of_n
mkdir -p "$OUT" results/geometry_framediff/best_of_n
echo "host: $(hostname)  git: $(git rev-parse --short HEAD)  seed: $SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I geometry_framediff/best_of_n.py --fd-root "$DATA_ROOT/src/se3_diffusion" --cache "$RAW/igso3_cache" \
    --out "$OUT" --seed "$SEED" ${DRY:+--dry}
rc=$?
cp "$OUT"/best_of_n_s$SEED*.json results/geometry_framediff/best_of_n/ 2>/dev/null
echo "exit $rc"
exit $rc
