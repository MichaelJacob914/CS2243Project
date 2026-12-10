#!/bin/bash
#SBATCH --job-name=gd_stage2
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 2 on the gait model: seed-matched sweep of the steering step and strength (motion/stage2_sweep.py).
# Resumable: finished arms are skipped after a requeue or a resubmission.
#   sbatch --job-name=gd_speed_s0 motion/stage2.sbatch speed 0
#   sbatch --job-name=gd_force     motion/stage2.sbatch force "0 1 2"
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
TASK=${1:?task}; SEEDS=${2:?seeds}
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/motion/night1209/stage2
mkdir -p "$OUT" results/motion/night1209
echo "git: $(git rev-parse --short HEAD) (motion/ is uncommitted) host: $(hostname) task: $TASK seeds: $SEEDS restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rc=0
for SEED in $SEEDS; do
  "$DATA_ROOT/venvs/adsrl/bin/python" -I motion/stage2_sweep.py --gd-root "$DATA_ROOT/src/GaitDynamics" \
      --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1 --out "$OUT" --task "$TASK" --seed "$SEED" \
      2>&1 | grep --line-buffered -v -E "Warning|warnings.warn|^  [a-z_]+ = |^    "
  [ ${PIPESTATUS[0]} -eq 0 ] || rc=1
  cp "$OUT/${TASK}_s$SEED.jsonl" results/motion/night1209/ 2>/dev/null
done
echo "exit $rc"
exit $rc
