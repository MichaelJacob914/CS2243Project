#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
source scripts/exp15/slurm/env.sh
$PY scripts/exp28/redesign_rl_guidance_figs.py figures/redesign-guidance-20261209 && echo DONE
