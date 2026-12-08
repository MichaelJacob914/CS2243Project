#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
source scripts/exp15/slurm/env.sh
$PY scripts/exp28/figure.py figures/exp28 && cp figures/exp28/robomimic_critic.png figures/exp28/avoid_mc_critic.png report/meeting-2026-12-08/figs/ && echo DONE
