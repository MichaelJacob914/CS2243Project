#!/bin/bash
#SBATCH --job-name=gd_report
#SBATCH --account=hankyang_lab
#SBATCH --partition=shared,sapphire
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Morning report of the gait-model night runs (motion/report.py): REPORT.md + sweep.png in results/motion/night1209.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243/venvs/adsrl/bin/python -I motion/report.py results/motion/night1209 2>&1 | grep -v -E "Warning|warnings.warn"
echo "exit ${PIPESTATUS[0]}"
