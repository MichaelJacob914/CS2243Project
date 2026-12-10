#!/bin/bash
#SBATCH --job-name=gd_stage45
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 4 (does the model keep a steering edit) or stage 5 (onset of the force cap without anchor, finer early grid).
#   sbatch --job-name=gd_ret_s0   motion/stage45.sbatch 4 0
#   sbatch --job-name=gd_onset_s0 motion/stage45.sbatch 5 0        (add DRY=1 for the tiny check on gpu_test)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
WHICH=${1:?4 or 5}; SEED=${2:-0}
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY="$DATA_ROOT/venvs/adsrl/bin/python"
OUT=$DATA_ROOT/runs/$USER/motion/wave3
mkdir -p "$OUT" results/motion/wave3
echo "git: $(git rev-parse --short HEAD) (motion/ is uncommitted) host: $(hostname) stage: $WHICH seed: $SEED restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
FILTER='Warning|warnings.warn|^  [a-z_]+ = |^      '
if [ "$WHICH" = 4 ]; then
  $PY -I motion/stage4_retention.py --gd-root "$DATA_ROOT/src/GaitDynamics" --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1 \
      --ref-dir "$DATA_ROOT/runs/$USER/motion/night1209/stage2" --out "$OUT" --seed "$SEED" ${DRY:+--dry} 2>&1 | grep --line-buffered -v -E "$FILTER"
  rc=${PIPESTATUS[0]}; cp "$OUT"/retention_s$SEED*.json results/motion/wave3/ 2>/dev/null
else
  $PY -I motion/stage5_onset.py --gd-root "$DATA_ROOT/src/GaitDynamics" --exp14 scripts/exp14 --out "$OUT" --seed "$SEED" \
      ${TASK:+--task $TASK} ${DRY:+--dry} 2>&1 | grep --line-buffered -v -E "$FILTER"
  rc=${PIPESTATUS[0]}; cp "$OUT"/onset*_s$SEED*.json results/motion/wave3/ 2>/dev/null
fi
echo "exit $rc"
exit $rc
