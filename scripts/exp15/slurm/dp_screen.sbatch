#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# Hard-task screen over Diffusion Policy (Chi et al.) low-dim checkpoints: fetch them (dp_fetch.py, resumable), base
# success under DDIM-8/20 in the RL env (dp_base_success.py, 50 random inits, background), and windows at K=8 (set dp).
# Env: NAMES (default: the robomimic hard-task candidates below). Requeue-safe: every step skips finished outputs.
source scripts/exp15/slurm/env.sh
NAMES=${NAMES:-"tool_hang_ph_cnn tool_hang_ph_transformer transport_mh_cnn transport_mh_transformer transport_ph_cnn transport_ph_transformer square_mh_cnn square_mh_transformer"}
$PY scripts/exp15/dp_fetch.py
$PY scripts/exp15/dp_base_success.py --names $NAMES --K 8 20 --n_test 50 --out $WINDOWS_OUT/dp_screen \
  > logs/slurm/dp_screen_${SLURM_JOB_ID}.log 2>&1 &
for n in $NAMES; do
  $PY scripts/exp15/measure_windows.py --task dp:$n --ddim_steps 8 --n_states 100 --out $WINDOWS_OUT/dp/${n}_K8 || echo "FAILED dp:$n"
done
wait
$PY scripts/exp15/summarize_windows.py $WINDOWS_OUT/dp
cat $WINDOWS_OUT/dp_screen/*.json
