#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp33/exp34: GR00T N1.5 prompt swap at flow step k on RoboCasa365 (scripts/exp33/gr00t_prompt_swap.py).
# One process, NENV async envs (~22 GB GPU with 7 envs, so A100-40GB fits). TASKS and CONDS are space-separated.
# Finished (task, condition) cells are skipped on rerun, so requeue is safe.
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 USE_TF=0
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
CK=${CK:-$R/ckpt/gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000}
$R/venv-gr00t/bin/python scripts/exp33/gr00t_prompt_swap.py --model_path $CK --out_dir $R/evals/${TAG:-prompt_swap} \
  --tasks $TASKS --conditions $CONDS --n_episodes ${NEP:-50} --n_envs ${NENV:-7}
echo DONE
