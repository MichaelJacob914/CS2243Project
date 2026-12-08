#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp28 phase 1: base-policy rollouts of robomimic square and can (x_T seed 1000, reset seeds 100000 + e; evaluation
# uses seed 0 / 1000 + e), then one success-critic ensemble per task (scripts/exp27/mc_critic.py --label success).
# Starts with a ~5 min smoke (30 episodes, 2 epochs, a 21-episode select check with the critic) so a code error fails fast.
set -e
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=${OUT:-/n/netscratch/qianqian_lab/Lab/mgjacob/exp28/critics}
EPS=${EPISODES:-4000}; EPOCHS=${EPOCHS:-30}
mkdir -p $D/smoke logs/exp28
G=/n/netscratch/qianqian_lab/Lab/mgjacob/exp20/gate
$PY scripts/exp27/mc_critic.py collect_robo --policy square --episodes 30 --n_envs 7 --out $D/smoke > logs/exp28/smoke.log 2>&1
$PY scripts/exp27/mc_critic.py fit --data $D/smoke/square.npz --label success --epochs 2 --out $D/smoke/square.pt >> logs/exp28/smoke.log 2>&1
$PY scripts/exp19/robomimic_guidance.py --task square --mcq_ckpt $D/smoke/square.pt --mcq_beta 1 --select_ks 0 7 \
  --select_n 4 --gate $G --episodes 14 --n_envs 7 --threads 1 --out $D/smoke/select >> logs/exp28/smoke.log 2>&1
echo "smoke OK"
for p in square can; do
  [ -f $D/$p.npz ] || $PY scripts/exp27/mc_critic.py collect_robo --policy $p --episodes $EPS --n_envs ${N_ENVS:-14} --out $D > logs/exp28/collect_$p.log 2>&1 &
done
wait
for p in square can; do
  [ -f $D/$p.pt ] || $PY scripts/exp27/mc_critic.py fit --data $D/$p.npz --label success --epochs $EPOCHS --threads 4 --out $D/$p.pt > logs/exp28/fit_$p.log 2>&1 &
done
wait
grep -h "\[collect\] [a-z]*:\|\[fit\] /" logs/exp28/collect_*.log logs/exp28/fit_*.log
echo DONE
