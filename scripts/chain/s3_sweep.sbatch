#!/bin/bash
#SBATCH --job-name=s3_toolhang
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --mem=192G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
# Stage 3: Tool Hang from the selected weak base, one seed, four arms in one CUDA MPS pack on one GPU:
#   k0      standard DSRL (agent noise replaces x_T, box [-1, 1])
#   k3, k5  noise injected at DDIM step 3 / 5 of 20 (Charles's best steps on transport)
#   sphere  step 0 with the agent noise rescaled to the length of a normal start noise (is step 0 worse only
#           because box noise is smaller than what the policy was trained on?)
#   sbatch scripts/chain/s3_sweep.sbatch <seed>
# Resumable: a requeue or a resubmission continues every run from its latest.pt (saved every eval and every 30 min).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
SEED=${1:?seed}
SCR=$RUNS_ROOT/chain/s3_toolhang; OUT=logs/chain/s3_toolhang_s${SEED}_${SLURM_JOB_ID}; mkdir -p "$SCR" "$OUT"
SEL=$(readlink -f "$DATA_ROOT/dppo_log/robomimic-pretrain/tool_hang/selected.pt") || { echo "S3_FAIL no selected.pt"; exit 1; }
echo "git: $(git rev-parse HEAD) host: $(hostname) seed: $SEED base: $SEL restart: ${SLURM_RESTART_COUNT:-0}"
# no point spending ~1.5 GPU-days if the base has no headroom or is too weak to steer: stop and let MJ decide
python - <<'PY' || { echo "S3_FAIL selected base outside [0.15, 0.75]; override with S3_FORCE=1"; [ "${S3_FORCE:-0}" = 1 ] || exit 1; }
import json, sys
s = json.load(open("results/chain/s3_toolhang/selected.json"))["success"]
print(f"selected base success {s:.3f}")
sys.exit(0 if 0.15 <= s <= 0.75 else 1)
PY
nvidia-smi --query-gpu=name,memory.total --format=csv
export ADSRL_RUNS_PER_GPU=4
export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS daemon started"; trap 'echo quit | nvidia-cuda-mps-control' EXIT
else echo "!! MPS daemon failed: runs will be time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
COMMON="--config-name=tool_hang wandb.mode=offline log_dir=$SCR resume=true steer.mode=fixed seed=$SEED eval_dump_every=5 ${S3_EXTRA:-}"
declare -A ARMS=([k0]="steer.k=0" [k3]="steer.k=3" [k5]="steer.k=5" [sphere]="steer.k=0 steer.param=sphere")
t0=$(date +%s); PIDS=(); NAMES=()
for arm in k0 k3 k5 sphere; do
  name=${arm}_s$SEED
  python train_adsrl.py $COMMON ${ARMS[$arm]} name=$name >> "$OUT/$name.log" 2>&1 &
  PIDS+=($!); NAMES+=($name)
done
rc=0
for i in "${!PIDS[@]}"; do wait ${PIDS[$i]}; e=$?; echo "[$(date +%T)] ${NAMES[$i]} exit $e after $(( $(date +%s) - t0 ))s"; [ $e -eq 0 ] || rc=1; done
mkdir -p results/chain/s3_toolhang/runs
for n in "${NAMES[@]}"; do cp "$SCR/adsrl/tool_hang/$n/eval_summary.csv" "results/chain/s3_toolhang/runs/$n.csv" 2>/dev/null; done
[ $rc -eq 0 ] || { echo "PACK_FAIL at least one run crashed (see $OUT)"; exit 1; }
echo "PACK_OK in $(( $(date +%s) - t0 ))s"
