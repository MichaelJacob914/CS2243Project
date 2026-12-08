#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
source scripts/exp15/slurm/env.sh
$PY scripts/exp28/compare_figs.py figures/compare-20261208 && echo DONE
