#!/bin/bash
#SBATCH --job-name=dfm_sweep
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Stage 2 (seed-matched steering sweep over the window start) for Dirichlet FM on Fly Brain enhancers.
#   sbatch sequence_dirichlet_fm/slurm/stage2_sweep.sbatch        (from the repository root)
# One file per arm under $OUT/arms; a restarted or requeued job continues where it stopped.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/sequence_dirichlet_fm/stage2
echo "host $(hostname)  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
"$DATA_ROOT/venvs/seq/bin/python" -I sequence_dirichlet_fm/sweep_steering.py \
    --repo "$DATA_ROOT/src/dirichlet-flow-matching" --workdir "$DATA_ROOT/dfm/workdir" \
    --data "$DATA_ROOT/dfm/data/DeepFlyBrain_data.pkl" --out "$OUT" --results results/sequence_dirichlet_fm \
    --n 1000 --batch 500 --paper-check 10434 "$@"
rc=$?
echo "exit $rc"
exit $rc
