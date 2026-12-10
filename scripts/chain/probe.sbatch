#!/bin/bash
#SBATCH --job-name=probe
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
# Per-step steering probe (no RL) on the released robomimic bases: scripts/chain/rm_windows.py per task.
#   sbatch scripts/chain/probe.sbatch [task ...]        (default: transport square can)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
TASKS=${*:-transport square can}
echo "git: $(git rev-parse HEAD) host: $(hostname) tasks: $TASKS"; nvidia-smi --query-gpu=name,memory.total --format=csv
rc=0
for t in $TASKS; do
  python scripts/chain/rm_windows.py --task "$t" --out_dir results/chain/probe || { echo "PROBE_FAIL $t"; rc=1; }
done
exit $rc
