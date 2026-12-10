#!/bin/bash
#SBATCH --job-name=gd_report3
#SBATCH --account=hankyang_lab
#SBATCH --partition=shared,sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Scores stage 3 against measured gait (motion/report3.py): REPORT3.md in results/motion/wave2.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243/venvs/adsrl/bin/python -I motion/report3.py results/motion/wave2 2>&1 | grep -v -E "Warning|warnings.warn"
echo "exit ${PIPESTATUS[0]}"
