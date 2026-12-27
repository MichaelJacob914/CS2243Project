#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: value-guided selection on SmolVLA (the pi0.5 select.sbatch, for SmolVLA): the final checkpoint of each SmolVLA
# DSRL run on TASK (plus:<name>), k in KS, one after another on one GPU, through smolvla_dsrl.sbatch with
# EXTRA="--eval_only 1 --select_n N --select_cand CAND". A k whose eval_select file exists is skipped (requeue-safe).
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
N=${N:-8}; CAND=${CAND:-gauss}
for K in ${KS:-0 3 6 9}; do
  d=$S/smolvla/adsrl_runs/exp36/smolvla_${TASK}_t0_qf10_k${K}_xtfull_lf3_abase_b2.5_s0
  [ -d $d/checkpoint ] || { echo "no checkpoint in $d"; exit 1; }
  [ -f $d/eval_select_${CAND}_N$N.csv ] && { echo "k$K done"; continue; }
  TASK=$TASK K=$K EXTRA="--eval_only 1 --select_n $N --select_cand $CAND" bash scripts/exp36/smolvla_dsrl.sbatch || exit 1
done
