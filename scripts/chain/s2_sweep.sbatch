#!/bin/bash
#SBATCH --job-name=s2_avoid
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=06:00:00
# Stage 2: one pack of obstacle-avoidance training runs on one GPU (CUDA MPS), fixed steering step per run.
#   sbatch scripts/chain/s2_sweep.sbatch <set> <task:k:seed> [<task:k:seed> ...]      (at most 7 runs per pack)
#   e.g. sbatch scripts/chain/s2_sweep.sbatch m1 route5:0:1 route5:8:1 gate:0:1 gate:8:1
# The gate tolerance comes from the calibration of that set (results/chain/s2_avoid/calib/calib_<set>.json).
# Extra train_adsrl overrides: S2_EXTRA="train.total_timesteps=100000" sbatch ...; gate difficulty: S2_GATE_TARGET=0.3
# Runs are resumable: resubmitting the same command continues from each run's last checkpoint.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
SET=$1; shift
N=$#; [ $N -ge 1 ] && [ $N -le 7 ] || { echo "need 1..7 run specs, got $N"; exit 2; }
export ADSRL_RUNS_PER_GPU=$N
SCR=$RUNS_ROOT/chain/s2_avoid; OUT=logs/chain/s2_avoid_${SLURM_JOB_ID}; mkdir -p "$SCR" "$OUT"
# Gate tolerance: the value at which the frozen policy passes the gate in S2_GATE_TARGET (default 0.15) of episodes,
# from the per-episode calibration records. Written to results/chain/s2_avoid/gate_tol_<set>.json for the summary.
TOL=$(python - "$SET" "${S2_GATE_TARGET:-0.15}" <<'PY'
import json, sys
import numpy as np
s, target = sys.argv[1], float(sys.argv[2])
d = np.load(f"results/chain/s2_avoid/calib/calib_{s}.npz")
e = np.sort(np.where(d["goal"], d["gate_err"], np.inf))
tol = float(e[max(int(round(target * len(e))) - 1, 0)])
json.dump({"set": s, "target_base_success": target, "gate_tol": tol, "base_success_at_tol": float((e <= tol).mean()), "n": int(len(e))},
          open(f"results/chain/s2_avoid/gate_tol_{s}.json", "w"))
print(tol)
PY
) || { echo "GATE_FAIL no calibration for $SET"; exit 1; }
echo "git: $(git rev-parse HEAD) host: $(hostname) set: $SET gate_tol: $TOL runs: $*"; nvidia-smi --query-gpu=name,memory.total --format=csv
export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS daemon started"; trap 'echo quit | nvidia-cuda-mps-control' EXIT
else echo "!! MPS daemon failed: runs will be time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
# The s2_prep smoke runs solved both rewards within ~4,000 training steps at early steps, so the budget is short and
# the evals are dense early: 30-episode evals every 500 env steps up to 14k, 50-episode evals every 2,000 after.
COMMON="wandb.mode=offline log_dir=$SCR env.gate_tol=$TOL env.n_eval_envs=10 num_evals=50 eval_interval=125 +stochastic_eval=false \
train.total_timesteps=40000 train.early_eval_every=500 train.early_eval_until=14000 train.early_eval_episodes=30 \
resume=true checkpoint_every_evals=5 eval_dump_every=1000 ${S2_EXTRA:-}"
t0=$(date +%s); PIDS=(); NAMES=()
for spec in "$@"; do
  IFS=: read -r task k seed <<< "$spec"
  name=${task}_k${k}_s${seed}
  python train_adsrl.py --config-name=avoid_$SET steer.mode=fixed steer.k=$k env.task=$task seed=$seed name=$name $COMMON > "$OUT/$name.log" 2>&1 &
  PIDS+=($!); NAMES+=($name)
done
rc=0
for i in "${!PIDS[@]}"; do wait ${PIDS[$i]}; e=$?; echo "[$(date +%T)] ${NAMES[$i]} exit $e after $(( $(date +%s) - t0 ))s"; [ $e -eq 0 ] || rc=1; done
mkdir -p results/chain/s2_avoid/runs
for n in "${NAMES[@]}"; do cp "$SCR/adsrl/avoid_$SET/$n/eval_summary.csv" "results/chain/s2_avoid/runs/${SET}_$n.csv" 2>/dev/null; done
[ $rc -eq 0 ] || { echo "PACK_FAIL at least one run crashed (see $OUT)"; exit 1; }
echo "PACK_OK in $(( $(date +%s) - t0 ))s"
