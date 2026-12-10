#!/bin/bash
#SBATCH --job-name=s3_pretrain
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
# Stage 3 base policy: DPPO diffusion-MLP pretraining on the Tool Hang PH demos (cfg/dppo_pretrain/
# tool_hang_pre_diffusion_mlp.yaml), checkpoint every 150 epochs. Writes the run dir to
# results/chain/s3_toolhang/pretrain_dir.txt for s3_select. Not preemptible (DPPO pretraining has no resume).
#   sbatch scripts/chain/s3_pretrain.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
OUT=results/chain/s3_toolhang; mkdir -p "$OUT"
echo "git: $(git rev-parse HEAD) host: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== env check =="  # fail now rather than after hours of pretraining
python - <<'PY' || { echo "S3_FAIL Tool Hang env does not build"; exit 1; }
import os, sys
import numpy as np
sys.path.insert(0, "dsrl")
import adsrl  # noqa: F401  (puts dsrl/dppo on sys.path)
from env_utils import make_robomimic_env
env = make_robomimic_env(env="tool_hang", normalization_path=os.path.join(os.environ["DATA_ROOT"], "dppo_log/robomimic/tool_hang/normalization.npz"),
                         low_dim_keys=["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"], dppo_path="dsrl/dppo")
obs = env.reset()
obs = obs[0] if isinstance(obs, tuple) else obs
o = obs["state"] if isinstance(obs, dict) else obs
for _ in range(5):
    out = env.step(np.zeros(7, np.float32))
print("Tool Hang env OK, obs shape", np.asarray(o).shape)
assert np.asarray(o).shape[-1] == 53
PY

echo "== pretrain =="
export DPPO_LOG_DIR=$DATA_ROOT/dppo_log DPPO_DATA_DIR=$DATA_ROOT/dppo_log
LOGDIR=$DATA_ROOT/dppo_log/robomimic-pretrain/tool_hang/s3_${SLURM_JOB_ID}
echo "$LOGDIR" > "$OUT/pretrain_dir.txt"
t0=$(date +%s); mkdir -p logs/chain; PLOG=logs/chain/s3_pretrain_${SLURM_JOB_ID}.log
( cd dsrl/dppo && python script/run.py --config-path="$SLURM_SUBMIT_DIR/cfg/dppo_pretrain" \
    --config-name=tool_hang_pre_diffusion_mlp logdir="$LOGDIR" ) > "$PLOG" 2>&1
rc=$?
tail -30 "$PLOG"
ls "$LOGDIR/checkpoint" 2>/dev/null
[ $rc -eq 0 ] && [ -f "$LOGDIR/checkpoint/state_3000.pt" ] || { echo "S3_FAIL pretraining (exit $rc)"; exit 1; }
echo "S3_PRETRAIN_OK in $(( $(date +%s) - t0 ))s: $LOGDIR"
