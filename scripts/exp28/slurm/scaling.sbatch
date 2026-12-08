#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp28c data scaling: refit the square / can success critics on the first M of the 4,000 base episodes
# (M = 100, 300, 1000; same 5-member recipe), then select with each at k {0, 2, 4} x N {4, 16}, beta 0, 200 eval eps
# (paired with exp23 / exp28 base). 3 runs x 9 sim workers in parallel per task.
set -e
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
C=/n/netscratch/qianqian_lab/Lab/mgjacob/exp28
mkdir -p $C/scaling logs/exp28
for t in square can; do
  for M in 100 300 1000; do
    [ -f $C/scaling/${t}_M$M.pt ] || $PY scripts/exp27/mc_critic.py fit --data $C/critics/$t.npz --label success --max_episodes $M --out $C/scaling/${t}_M$M.pt > logs/exp28/fit_${t}_M$M.log 2>&1 &
  done
done
wait
grep -h "\[fit\] /" logs/exp28/fit_*_M*.log
for t in square can; do
  for M in 100 300 1000; do
    $PY scripts/exp19/robomimic_guidance.py --task $t --no_base --mcq_ckpt $C/scaling/${t}_M$M.pt --mcq_beta 0 --select_ks 0 2 4 \
      --select_n 4 16 --gate /n/netscratch/qianqian_lab/Lab/mgjacob/exp20/gate --episodes 200 --n_envs 9 --threads 1 \
      --out $C/scaling/$t/M$M > logs/exp28/scaling_${t}_M$M.log 2>&1 &
  done
  wait
done
echo DONE
