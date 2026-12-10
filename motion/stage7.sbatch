#!/bin/bash
#SBATCH --job-name=gd_bon
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 7: best-of-N steering
#   sbatch --job-name=gd_bon_s0 motion/stage7.sbatch 0
#   DRY=1 sbatch --job-name=gd_bon_dry --partition=gpu_test --constraint=intel --time=00:30:00 motion/stage7.sbatch 0
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
SEED=${1:-0}
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY="$DATA_ROOT/venvs/adsrl/bin/python"
OUT=$DATA_ROOT/runs/$USER/motion/bon
mkdir -p "$OUT" results/motion/bon
echo "git: $(git rev-parse --short HEAD) host: $(hostname) seed: $SEED restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
FILTER='Warning|warnings.warn|^  [a-z_]+ = |^      '
$PY -I motion/stage7_best_of_n.py --gd-root "$DATA_ROOT/src/GaitDynamics" --out "$OUT" --seed "$SEED" ${DRY:+--dry} \
    2>&1 | grep --line-buffered -v -E "$FILTER"
rc=${PIPESTATUS[0]}
cp "$OUT"/best_of_n_v2_s$SEED*.json results/motion/bon/ 2>/dev/null
echo "exit $rc"
exit $rc
