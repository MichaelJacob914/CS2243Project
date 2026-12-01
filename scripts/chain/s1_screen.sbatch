#!/bin/bash
#SBATCH --job-name=s1_screen
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=128G
#SBATCH --time=08:00:00
# Stage 1 (no RL): tests of the new sampler options, then the reach screen on can, square and transport
# (scripts/chain/screen_reach.py), three processes on one GPU, then the summary and its verdict.
# Submit from the project root: sbatch [--dependency=afterok:<stage 0 job>] scripts/chain/s1_screen.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
TAG=s1_${SLURM_JOB_ID}; SCR=$RUNS_ROOT/chain/$TAG; OUT=logs/chain/$TAG; mkdir -p "$SCR" "$OUT"
RES=results/chain/s1_screen; mkdir -p $RES
echo "git: $(git rev-parse HEAD) host: $(hostname)"; nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== [1/3] pytest (sampler) =="
python -m pytest tests/test_sampler.py tests/test_sampler_multi.py tests/test_w_scale.py tests/test_kick.py -q -x -p no:cacheprovider 2>&1 | tail -8
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "GATE_FAIL pytest"; exit 1; }

echo "== [2/3] screen =="
# CUDA MPS lets the packed runs share the GPU; its pipes must be on node-local disk (same recipe as the
# ImpedanceMimic packs). Without it the runs are time-sliced and several times slower.
export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS daemon started"; trap 'echo quit | nvidia-cuda-mps-control' EXIT
else echo "!! MPS daemon failed: runs will be time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
t0=$(date +%s); PIDS=()
python scripts/chain/screen_reach.py --task can       --n_episodes 200 --n_envs 20 --out_dir $RES > "$OUT/can.log" 2>&1 & PIDS+=($!)
python scripts/chain/screen_reach.py --task square    --n_episodes 200 --n_envs 20 --out_dir $RES > "$OUT/square.log" 2>&1 & PIDS+=($!)
python scripts/chain/screen_reach.py --task transport --n_episodes 100 --n_envs 20 --out_dir $RES > "$OUT/transport.log" 2>&1 & PIDS+=($!)
rc=0; for p in "${PIDS[@]}"; do wait $p; e=$?; echo "[$(date +%T)] pid $p exit $e after $(( $(date +%s) - t0 ))s"; [ $e -eq 0 ] || rc=1; done
[ $rc -eq 0 ] || { echo "GATE_FAIL a screen process crashed (see $OUT)"; tail -15 "$OUT"/*.log; exit 1; }

echo "== [3/3] summary =="
python scripts/chain/summarize_screen.py $RES || { echo "GATE_FAIL summary"; exit 1; }
echo "STAGE1_OK in $(( $(date +%s) - t0 ))s"
