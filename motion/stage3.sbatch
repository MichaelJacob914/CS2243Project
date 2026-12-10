#!/bin/bash
#SBATCH --job-name=gd_stage3
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 3 on the gait model: speed by gradient and a timing-free anchor (motion/stage3_speed.py). Resumable.
#   sbatch --job-name=gd_s3_s0 motion/stage3.sbatch 0            (add DRY=1 for the tiny check on gpu_test)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
SEED=${1:-0}
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/motion/wave2/stage3
mkdir -p "$OUT" results/motion/wave2
echo "git: $(git rev-parse --short HEAD) (motion/ is uncommitted) host: $(hostname) seed: $SEED restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$DATA_ROOT/venvs/adsrl/bin/python" -I motion/stage3_speed.py --gd-root "$DATA_ROOT/src/GaitDynamics" \
    --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1 --out "$OUT" --seed "$SEED" ${DRY:+--dry} \
    2>&1 | grep --line-buffered -v -E "Warning|warnings.warn|^  [a-z_]+ = |^    "
rc=${PIPESTATUS[0]}
cp "$OUT"/speed3_s$SEED*.jsonl "$OUT/measured.json" results/motion/wave2/ 2>/dev/null
echo "exit $rc"
exit $rc
