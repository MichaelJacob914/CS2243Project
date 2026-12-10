#!/bin/bash
#SBATCH --job-name=gd_force_lookahead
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
# Gait force cap at early steps with a lookahead gradient (motion_checks/force_lookahead.py), one seed per job.
#   SEED=0 sbatch motion_checks/force_lookahead.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
SEED=${SEED:?}
OUT=$DATA_ROOT/runs/$USER/motion_checks/force_lookahead_s$SEED
mkdir -p "$OUT" results/motion_checks
echo "git: $(git rev-parse --short HEAD) (uncommitted work) host: $(hostname) seed $SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$DATA_ROOT/venvs/adsrl/bin/python" -I motion_checks/force_lookahead.py --gd-root "$DATA_ROOT/src/GaitDynamics" \
    --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1 --out "$OUT" --seeds "$SEED" \
    2>&1 | grep --line-buffered -v -E "Warning|warnings.warn"
rc=${PIPESTATUS[0]}
cp "$OUT/force_lookahead.json" "results/motion_checks/force_lookahead_s$SEED.json" 2>/dev/null
echo "exit $rc" | tee "$OUT/done"
exit $rc
