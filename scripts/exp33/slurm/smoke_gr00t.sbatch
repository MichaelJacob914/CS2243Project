#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp33 step 3: GPU smoke of GR00T N1.5 (pretraining checkpoint-80000) on one RoboCasa365 atomic task, target split,
# 10 episodes over 5 async envs. Checks policy load, EGL rendering, the server/client loop and the stats file.
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1
export USE_TF=0  # transformers would import the [base] extra's tensorflow 2.15, which needs numpy<2
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
CK=$R/ckpt/gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000
$R/venv-gr00t/bin/python scripts/exp33/gr00t_robocasa_eval.py --model_path $CK --split target \
  --tasks ${TASKS:-OpenDrawer} --n_episodes ${NEP:-10} --n_envs ${NENV:-5} --video \
  --out_dir $R/evals/${TAG:-smoke_pretrain80k_$SLURM_JOB_ID}
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo DONE
