#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: summarize LIBERO-Plus windows (ROOT; default the pi0.5 ones) (scripts/exp15/pi05_summarize.py; numpy only) -> summary.json + report.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
P=/n/netscratch/qianqian_lab/Lab/mgjacob/pi05
cd scripts/exp15 && $P/.venv-pi05/bin/python pi05_summarize.py ${ROOT:-$P/exp36/windows}
