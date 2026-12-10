#!/bin/bash
#SBATCH --job-name=geom_windows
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
# Stage 1 on FrameDiff (decision windows, no steering). Resumes from the files already in the raw directory.
#   sbatch geometry_framediff/stage1_windows.sbatch                 default sampler (noise scale 0.1)
#   NOISE=1.0 TAG=_ns1 sbatch geometry_framediff/stage1_windows.sbatch     full-noise sampler, separate files
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY=$DATA_ROOT/venvs/geom/bin/python
RAW=$DATA_ROOT/runs/$USER/geometry_framediff
NOISE=${NOISE:-0.1}; TAG=${TAG:-}
OUT=$RAW/stage1$TAG
echo "host: $(hostname)  git: $(git rev-parse --short HEAD) (geometry_framediff/ is uncommitted)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -I geometry_framediff/measure_windows.py --fd-root "$DATA_ROOT/src/se3_diffusion" --cache "$RAW/igso3_cache" \
    --out "$OUT" --results results/geometry_framediff --tag "$TAG" --noise-scale "$NOISE" \
    --n 128 --P 64 --M 8 --n-fracs 20 --compare-T 500 --n-compare 64 --n-null 2048 --batch 128
rc=$?
echo "exit $rc" | tee "$OUT/done"
exit $rc
