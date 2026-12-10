#!/bin/bash
#SBATCH --job-name=geom_designability
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Designability of steered FrameDiff backbones (geometry_framediff/designability.py): ProteinMPNN designs
# sequences for each cached backbone, ESMFold folds them back, scTM / scRMSD / designable fraction per arm.
#
# The backbones are read from the validity run's cached frames (no regeneration: those coordinates reproduce the
# published hit values exactly). Resumable per arm - an arm already present in the results JSON is skipped, so a
# requeue preemption costs at most the arm in flight.
#
#   [ARMS=base,helix_030_040_s100] [EXTRA="--n 50 --n-seq 4"] sbatch geometry_framediff/designability.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
export HF_HOME=$DATA_ROOT/hf                     # ESMFold weights on netscratch, never in $HOME
export TOKENIZERS_PARALLELISM=false
OUT=$RAW/designability
mkdir -p "$OUT"
echo "host: $(hostname)  git: $(git rev-parse --short HEAD) (uncommitted work)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I geometry_framediff/designability.py --fd-root "$DATA_ROOT/src/se3_diffusion" --cache "$RAW/igso3_cache" \
    --arms-dir "$RAW/validity" --out "$OUT" --results results/geometry_framediff \
    ${ARMS:+--arms "$ARMS"} ${EXTRA:-}
rc=$?
echo "exit $rc" | tee "$OUT/done"
exit $rc
