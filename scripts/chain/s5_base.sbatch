#!/bin/bash
#SBATCH --job-name=s5_base
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128G
#SBATCH --time=01:30:00
# Stage 5 reference: success of the plain pi0.5 policy (no steering, query_freq 10, 50 episodes per task) on the
# eight LIBERO-90 tasks of the held-out-task sweep. Held-out results are read against these numbers.
#   sbatch scripts/chain/s5_base.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env_pi05.sh
echo "host $(hostname) job $SLURM_JOB_ID"; nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p results/chain/s5_loto
rm -f results/chain/s5_loto/base_eval_qf10.csv   # base_eval.py appends: a requeued job must not duplicate rows
python scripts/pi0/base_eval.py --model pi05 --noise full --query_freq 10 --suite libero_90 \
    --tasks ${S5_TASKS:-12 13 14 28 60 77 79 82} --episodes 50 --n_envs 25 --out results/chain/s5_loto/base_eval_qf10.csv
cat results/chain/s5_loto/base_eval_qf10.csv | cut -d, -f1-8
echo S5_BASE_OK
