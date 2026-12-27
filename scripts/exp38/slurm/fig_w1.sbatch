#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 W1 figure (scripts/exp38/fig_w1_shift.py): matplotlib only, no GPU, reads the finished authority csvs.
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
export PYTHONPATH=$PWD MPLBACKEND=Agg
$S/exp33_robocasa/venv-pi05-robocasa/bin/python scripts/exp38/fig_w1_shift.py
