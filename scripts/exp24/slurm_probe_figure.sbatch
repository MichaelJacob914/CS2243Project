#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
source scripts/exp15/slurm/env.sh
$PY scripts/exp24/probe_figure.py figures/compare-20261208 && echo DONE
