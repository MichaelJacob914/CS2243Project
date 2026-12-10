#!/bin/bash
#SBATCH --job-name=geom_sweep
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 2 on FrameDiff (seed-matched steering sweep). One file per arm; a requeued job skips finished arms.
#   GOAL=rg sbatch geometry_framediff/stage2_sweep.sbatch       GOAL=helix sbatch geometry_framediff/stage2_sweep.sbatch
# The two goals share the unsteered samples (same seeds) and write sweep_<goal>.json; merge with merge_sweeps.py.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
GOAL=${GOAL:?set GOAL=rg or GOAL=helix}
OUT=$RAW/stage2_$GOAL
echo "host: $(hostname)  git: $(git rev-parse --short HEAD) (geometry_framediff/ is uncommitted)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I geometry_framediff/sweep_steering.py --fd-root "$DATA_ROOT/src/se3_diffusion" --cache "$RAW/igso3_cache" \
    --out "$OUT" --results results/geometry_framediff --tag "_$GOAL" --goals "$GOAL" --n 100 \
    --scales-rg "${SCALES_RG:-0.03,0.1,0.3,1,3,10}" --scales-helix "${SCALES_HELIX:-1,3,10,30,100,300}" \
    --batch 100 --grad-batch 50
rc=$?
if [ $rc -eq 0 ]; then
    $PY -I geometry_framediff/merge_sweeps.py --results results/geometry_framediff || true
fi
echo "exit $rc" | tee "$OUT/done"
exit $rc
