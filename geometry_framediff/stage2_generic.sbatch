#!/bin/bash
#SBATCH --job-name=geom_s2
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Further stage 2 runs on FrameDiff (replications and skip-the-early-steps schedules). One file per arm; resumes.
#   NAME=<run name> GOAL=rg|helix [SEED=0] [NS=0.1] [ARMS=window|suffix] sbatch geometry_framediff/stage2_generic.sbatch
# Writes results/geometry_framediff/runs/<NAME>/sweep_<GOAL>.{json,png}; the main sweep.json is not touched.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
NAME=${NAME:?}; GOAL=${GOAL:?}; SEED=${SEED:-0}; NS=${NS:-0.1}; ARMS=${ARMS:-window}
OUT=$RAW/stage2_${NAME}_$GOAL
echo "host: $(hostname)  git: $(git rev-parse --short HEAD) (uncommitted work)  $NAME goal $GOAL seed $SEED noise $NS arms $ARMS"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I geometry_framediff/sweep_steering.py --fd-root "$DATA_ROOT/src/se3_diffusion" --cache "$RAW/igso3_cache" \
    --out "$OUT" --results "results/geometry_framediff/runs/$NAME" --tag "_$GOAL" --goals "$GOAL" --n 100 \
    --seed "$SEED" --noise-scale "$NS" --arms "$ARMS" \
    --scales-rg "${SCALES_RG:-0.03,0.1,0.3,1,3}" --scales-helix "${SCALES_HELIX:-1,3,10,30,100}" \
    --batch 100 --grad-batch 50
rc=$?
echo "exit $rc" | tee "$OUT/done"
exit $rc
