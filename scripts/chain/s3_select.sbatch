#!/bin/bash
#SBATCH --job-name=s3_select
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --requeue
# Stage 3: score every Tool Hang pretraining checkpoint (100 episodes each), link the one near 45% success as
# selected.pt, then run the per-step probe (no RL) on it. Resumable (finished checkpoints are skipped).
#   sbatch scripts/chain/s3_select.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
OUT=results/chain/s3_toolhang
PDIR=$(cat "$OUT/pretrain_dir.txt") || { echo "S3_FAIL no pretrain_dir.txt"; exit 1; }
echo "git: $(git rev-parse HEAD) host: $(hostname) pretrain: $PDIR"; nvidia-smi --query-gpu=name,memory.total --format=csv
python scripts/chain/s3_select.py --pretrain_dir "$PDIR" --out_dir "$OUT" || { echo "S3_FAIL selection"; exit 1; }
SEL=$(python -c "import json; print(json.load(open('$OUT/selected.json'))['ckpt'])")
python scripts/chain/rm_windows.py --task tool_hang --network_path "$SEL" --out_dir results/chain/probe || echo "probe on Tool Hang failed (selection is still valid)"
echo "S3_SELECT_OK: $SEL"
