#!/bin/bash
#SBATCH --job-name=gd_force_validity
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Gait force cap: is the late cap a change of gait or an edit of the force channels? (motion_checks/force_validity.py)
#   sbatch motion_checks/force_validity.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/motion_checks/force_validity
echo "git: $(git rev-parse --short HEAD) (uncommitted work) host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$DATA_ROOT/venvs/adsrl/bin/python" -I motion_checks/force_validity.py --gd-root "$DATA_ROOT/src/GaitDynamics" \
    --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1 --out "$OUT" --seeds 0 1 2 \
    2>&1 | grep --line-buffered -v -E "Warning|warnings.warn"
rc=${PIPESTATUS[0]}
mkdir -p results/motion_checks
cp "$OUT/force_validity.json" results/motion_checks/ 2>/dev/null
echo "exit $rc" | tee "$OUT/done"
exit $rc
