#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
source scripts/exp15/slurm/env.sh
$PY scripts/exp29/summary.py figures/exp29 && echo DONE
