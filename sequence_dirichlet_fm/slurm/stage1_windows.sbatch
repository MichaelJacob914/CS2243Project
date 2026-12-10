#!/bin/bash
#SBATCH --job-name=dfm_windows
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 1 (decision windows, no steering) for Dirichlet FM on Fly Brain enhancers.
#   sbatch sequence_dirichlet_fm/slurm/stage1_windows.sbatch        (from the repository root)
# torch 2.4.1 + CUDA 12.1: A100 / H100 / H200 only (the constraint keeps the job off Blackwell cards and MIG slices).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/sequence_dirichlet_fm/stage1
echo "host $(hostname)  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
"$DATA_ROOT/venvs/seq/bin/python" -I sequence_dirichlet_fm/measure_windows.py \
    --repo "$DATA_ROOT/src/dirichlet-flow-matching" --workdir "$DATA_ROOT/dfm/workdir" \
    --data "$DATA_ROOT/dfm/data/DeepFlyBrain_data.pkl" --out "$OUT" --results results/sequence_dirichlet_fm \
    --n-chain 1000 --n-base 128 --n-regen 16 --step-stride 5 --batch 500 "$@"
rc=$?
echo "exit $rc"
exit $rc
