#!/bin/bash
#SBATCH --job-name=gd_smoke
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# First test of the public GaitDynamics diffusion model on our clips (motion/smoke.py). No training.
#   sbatch motion/smoke.sbatch            (from the repository root)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/motion/smoke_$SLURM_JOB_ID
echo "git: $(git rev-parse --short HEAD) (motion/ is uncommitted) host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$DATA_ROOT/venvs/adsrl/bin/python" -I motion/smoke.py \
    --gd-root "$DATA_ROOT/src/GaitDynamics" \
    --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1 \
    --out "$OUT" 2>&1 | grep --line-buffered -v -E "Warning|warnings.warn"
rc=${PIPESTATUS[0]}
mkdir -p results/motion
cp "$OUT/smoke.json" "$OUT/smoke.png" results/motion/ 2>/dev/null
echo "exit $rc"
exit $rc
