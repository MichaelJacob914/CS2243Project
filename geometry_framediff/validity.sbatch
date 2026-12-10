#!/bin/bash
#SBATCH --job-name=geom_validity
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:30:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Model-based validity of steered FrameDiff backbones (geometry_framediff/validity_renoise.py). Resumes per arm.
#   ARMS="rg:90:100:0.3,rg:0:100:0.3" [NAME=validity] [EXTRA="--seed 1 --grad-batch 20"] sbatch geometry_framediff/validity.sbatch
# (export the variables in the shell; do not pass ARMS through --export, its commas would cut the list)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
NAME=${NAME:-validity}
OUT=$RAW/$NAME
echo "host: $(hostname)  git: $(git rev-parse --short HEAD) (uncommitted work)  arms: ${ARMS:?}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I geometry_framediff/validity_renoise.py --fd-root "$DATA_ROOT/src/se3_diffusion" --cache "$RAW/igso3_cache" \
    --out "$OUT" --results results/geometry_framediff --name "$NAME" --arms "$ARMS" ${EXTRA:-}
rc=$?
echo "exit $rc" | tee "$OUT/done"
exit $rc
