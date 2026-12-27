#!/bin/bash
# exp35 smoke (run inside an allocation, e.g. srun --overlap): sampler parity vs GR00T's action head, then a tiny
# DSRL run at k=2 (short episodes, few updates) through train/eval/checkpoint/resume.
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 USE_TF=0 PYTHONPATH=$PWD
CK=$R/ckpt/gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000
OUT=$R/exp35/smoke_$(date +%H%M)
PY=$R/venv-gr00t/bin/python
$PY scripts/exp35/smoke_parity.py $CK OpenDrawer
ARGS="--task OpenDrawer --k 2 --seed 0 --logdir $OUT --model_path $CK --total_env_steps 600 --n_envs 2 --max_steps 48
  --eval_every 300 --eval_episodes 2 --start_online_updates 10 --multi_grad_step 2 --ckpt_every 100"
$PY train_adsrl_gr00t.py $ARGS
$PY train_adsrl_gr00t.py $ARGS --total_env_steps 600 | tail -3   # resume: must exit at once (already done)
cat $OUT/eval_summary.csv
echo SMOKE_OK
