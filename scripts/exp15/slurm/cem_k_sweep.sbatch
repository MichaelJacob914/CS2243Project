#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# No-RL test of where steering has authority: constant-noise CEM (scripts/cem_noise.py, one noise per task injected at
# step k) for Diffusion Policy checkpoint $DP at DDIM K=8, k in $KS (default 0..6), all in parallel.
# Budget per k: pop 16 x 4 episodes x 10 iterations, final 100 episodes. Finished runs (result.json) are skipped.
source scripts/exp15/slurm/env.sh
O=$RUNS_OUT/cem
for K in ${KS:-0 1 2 3 4 5 6}; do
  L=$O/${DP}_K8_k${K}_s1
  [ -e $L/result.json ] || { rm -rf $L; $PY scripts/cem_noise.py --task dp_robomimic --dp_name $DP --ddim_steps 8 --k $K --seed 1 \
     --pop 16 --episodes_per_cand 4 --iters 10 --n_envs 8 --final_envs 10 --final_episodes 100 --logdir $L \
     > logs/slurm/cem_${DP}_k${K}.log 2>&1 & }
done
wait
