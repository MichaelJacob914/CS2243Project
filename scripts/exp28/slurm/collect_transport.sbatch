#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp28b: base rollouts of robomimic transport (3,000 eps, 26 sim workers; reset 100000 + e, x_T seed 1000), then the
# success critic (scripts/exp27/mc_critic.py, same recipe as square / can).
set -e
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
D=/n/netscratch/qianqian_lab/Lab/mgjacob/exp28/critics
[ -f $D/transport.npz ] || $PY scripts/exp27/mc_critic.py collect_robo --policy transport --episodes ${EPISODES:-3000} --n_envs 26 --out $D > logs/exp28/collect_transport.log 2>&1
[ -f $D/transport.pt ] || $PY scripts/exp27/mc_critic.py fit --data $D/transport.npz --label success --threads 4 --out $D/transport.pt > logs/exp28/fit_transport.log 2>&1
grep -h "\[collect\] transport:\|\[fit\] /" logs/exp28/collect_transport.log logs/exp28/fit_transport.log
