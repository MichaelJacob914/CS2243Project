#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp27 phase 1: collect base rollouts for m1 / m2 / m3 in parallel (N_ENVS workers each), then fit one ensemble per
# (policy, gap 5-8). SMOKE=1: 100 episodes, 2 epochs, then a 26-episode avoid_guidance check with the smoke critic.
set -e
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=${OUT:-/n/netscratch/qianqian_lab/Lab/mgjacob/exp27/critics}
EPS=${EPISODES:-4000}; EPOCHS=${EPOCHS:-30}
mkdir -p $D
for p in ${POLICIES:-avoid_m1 avoid_m2 avoid_m3}; do
  [ -f $D/$p.npz ] || $PY_D3IL scripts/exp27/mc_critic.py collect --policy $p --episodes $EPS --n_envs ${N_ENVS:-8} --out $D > logs/exp27/collect_$p.log 2>&1 &
done
wait
for p in ${POLICIES:-avoid_m1 avoid_m2 avoid_m3}; do
  for g in 5 6 7 8; do
    [ -f $D/${p}_g$g.pt ] || $PY_D3IL scripts/exp27/mc_critic.py fit --data $D/$p.npz --gap $g --epochs $EPOCHS --out $D/${p}_g$g.pt > logs/exp27/fit_${p}_g$g.log 2>&1 &
  done
done
wait
grep -h "\[collect\] avoid\|\[fit\] /" logs/exp27/collect_*.log logs/exp27/fit_*.log
if [ -n "$SMOKE" ]; then
  $PY_D3IL scripts/exp21/avoid_guidance.py --policy avoid_m2 --mode 5 --mcq_ckpt $D/avoid_m2_g5.pt --mcq_beta 1 \
    --select_ks 0 5 --select_n 4 --episodes 26 --n_envs 13 --out $D/smoke_select
fi
echo DONE
