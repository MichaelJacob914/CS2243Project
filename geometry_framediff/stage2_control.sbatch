#!/bin/bash
#SBATCH --job-name=geom_control
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Controls for the stage 2 sweep on FrameDiff: is the wrong-way effect of early guidance specific to the gradient
# direction? Same seeds, same windows, same step norms; the step direction is flipped or random.
#   MODE=random sbatch geometry_framediff/stage2_control.sbatch      MODE=flip sbatch geometry_framediff/stage2_control.sbatch
# Writes results/geometry_framediff/control_<mode>.json (not merged into sweep.json).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
MODE=${MODE:?set MODE=random or MODE=flip}
OUT=$RAW/stage2_control_$MODE
echo "host: $(hostname)  git: $(git rev-parse --short HEAD) (geometry_framediff/ is uncommitted)  mode: $MODE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I geometry_framediff/sweep_steering.py --fd-root "$DATA_ROOT/src/se3_diffusion" --cache "$RAW/igso3_cache" \
    --out "$OUT" --results "$OUT/results" --tag "_$MODE" --goals rg,helix --n 100 --control "$MODE" \
    --kfracs 0.0,0.1,0.2,0.9 --scales-rg 0.3,1,3 --scales-helix 10,30,100 --batch 100 --grad-batch 50
rc=$?
[ $rc -eq 0 ] && cp "$OUT/results/sweep_$MODE.json" "results/geometry_framediff/control_$MODE.json"
echo "exit $rc" | tee "$OUT/done"
exit $rc
