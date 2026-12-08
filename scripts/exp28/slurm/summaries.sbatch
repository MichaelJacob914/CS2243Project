#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp27 / exp28 summaries (text tables + CSVs) into figures/exp27, figures/exp28, then the figures (copied to the
# meeting page).
source scripts/exp15/slurm/env.sh
$PY scripts/exp27/summary.py figures/exp27 > figures/exp27/summary.txt 2>&1
$PY scripts/exp28/summary.py figures/exp28 > figures/exp28/summary.txt 2>&1
$PY scripts/exp28/figure.py figures/exp28 && cp figures/exp28/robomimic_critic.png figures/exp28/avoid_mc_critic.png report/meeting-2026-12-08/figs/
echo DONE
