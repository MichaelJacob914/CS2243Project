#!/bin/bash
#SBATCH --job-name=gd_stage1
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 1 on the gait model: when is each feature fixed (motion/stage1_windows.py). No training.
#   sbatch motion/stage1.sbatch [seed]
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
SEED=${1:-0}
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/motion/night1209
mkdir -p "$OUT" results/motion/night1209
echo "git: $(git rev-parse --short HEAD) (motion/ is uncommitted) host: $(hostname) seed: $SEED restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$DATA_ROOT/venvs/adsrl/bin/python" -I motion/stage1_windows.py --gd-root "$DATA_ROOT/src/GaitDynamics" \
    --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1 --exp14 scripts/exp14 --seed "$SEED" \
    --out "$OUT/stage1_s$SEED" 2>&1 | grep --line-buffered -v -E "Warning|warnings.warn|^  [a-z_]+ = |^    "
rc=${PIPESTATUS[0]}
cp "$OUT/stage1_s$SEED/windows.json" results/motion/night1209/windows_s$SEED.json 2>/dev/null
cp "$OUT/stage1_s$SEED/windows.png" results/motion/night1209/windows_s$SEED.png 2>/dev/null
echo "exit $rc"
exit $rc
