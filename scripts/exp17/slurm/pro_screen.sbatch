#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=96G
#SBATCH --output=logs/slurm/%x_%j.out
# exp17: pi0.5 base success on LIBERO-PRO suites (dedicated GPU). Env: SUITES, EPISODES (50), N_ENVS (12).
bash scripts/exp17/screen_step.sh "$SUITES" ${EPISODES:-50} ${N_ENVS:-12}
