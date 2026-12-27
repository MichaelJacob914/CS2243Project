#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp35 diagnostic: GR00T noise authority per flow step k (scripts/exp35/diag/authority.py). One process, 8 env
# workers. Output appended to $R/exp35/authority/authority.jsonl.
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 USE_TF=0 PYTHONPATH=$PWD
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
mkdir -p $R/exp35/authority
rm -f $R/exp35/authority/authority.jsonl  # a requeued run starts over (it is short)
$R/venv-gr00t/bin/python scripts/exp35/diag/authority.py --model_path \
  $R/ckpt/gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000 \
  --tasks OpenDrawer CoffeeSetupMug TurnOnMicrowave PickPlaceDrawerToCounter --out $R/exp35/authority/authority.jsonl
