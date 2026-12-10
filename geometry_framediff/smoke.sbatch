#!/bin/bash
#SBATCH --job-name=geom_smoke
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Small real-size test of both FrameDiff stages (L = 100, T = 100, few samples) to check numbers, figures, timing
# and the guidance strength range before the night runs.   sbatch geometry_framediff/smoke.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
OUT=$RAW/smoke_$SLURM_JOB_ID
COMMON="--fd-root $DATA_ROOT/src/se3_diffusion --cache $RAW/igso3_cache --results results/geometry_framediff"
echo "host: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rc=0
$PY -I geometry_framediff/measure_windows.py $COMMON --out "$OUT/stage1" --tag _smoke \
    --n 16 --P 6 --M 4 --n-fracs 5 --compare-T 500 --n-compare 8 --n-null 128 --batch 16 || rc=1
$PY -I geometry_framediff/sweep_steering.py $COMMON --out "$OUT/stage2" --tag _smoke \
    --n 8 --kfracs 0.0,0.3,0.6,0.9 --scales-rg ${SCALES_RG:-0.03,0.3,3,30} --scales-helix ${SCALES_HELIX:-0.03,0.3,3,30} \
    --batch 8 --grad-batch 8 || rc=1
echo "exit $rc" | tee "$OUT/done"
exit $rc
