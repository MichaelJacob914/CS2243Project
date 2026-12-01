#!/bin/bash
#SBATCH --job-name=s0_regr
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=96G
#SBATCH --time=06:00:00
# Stage 0 gate: (1) the existing test suite passes in the rebuilt venv, (2) can at fixed k=0 (3 seeds) and
# k=4 (2 seeds), 200k env steps, reproduces exp_1_regression_base_eval_2026-11-03.md (same commands as
# scripts/slurm/exp1_xt_ablation.sbatch and exp1_k4_xt_inputs.sbatch). Exit code != 0 stops the chain.
# Submit from the project root: sbatch scripts/chain/s0_regression.sbatch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
export ADSRL_RUNS_PER_GPU=5
TAG=s0_${SLURM_JOB_ID}; SCR=$RUNS_ROOT/chain/$TAG; OUT=logs/chain/$TAG; mkdir -p "$SCR" "$OUT"
echo "git: $(git rev-parse HEAD) host: $(hostname) scratch: $SCR"; nvidia-smi --query-gpu=name,memory.total --format=csv

echo "== [1/3] pytest =="
# test_eval_seeding is the known upstream seeding bug (exp_2); the pi0 / pi0.5 tests need JAX (.venv-pi0).
python -m pytest tests -q -x -p no:cacheprovider -W ignore --ignore=tests/test_eval_seeding.py \
    --ignore-glob='tests/test_pi0*' --ignore=tests/test_pi05_sampler.py --ignore=tests/test_noise_pattern.py 2>&1 | tail -15
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "GATE_FAIL pytest"; exit 1; }

echo "== [2/3] regression pack =="
# CUDA MPS lets the packed runs share the GPU; its pipes must be on node-local disk (same recipe as the
# ImpedanceMimic packs). Without it the runs are time-sliced and several times slower.
export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS daemon started"; trap 'echo quit | nvidia-cuda-mps-control' EXIT
else echo "!! MPS daemon failed: runs will be time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
ADS="env.n_eval_envs=10 num_evals=200 deterministic_eval=True eval_interval=1500 wandb.mode=offline train.total_timesteps=200000 log_dir=$SCR steer.mode=fixed"
t0=$(date +%s); PIDS=()
for s in 1 2 3; do python train_adsrl.py --config-name=can $ADS steer.k=0 seed=$s name=k0_s$s > "$OUT/k0_s$s.log" 2>&1 & PIDS+=($!); done
for s in 1 2;   do python train_adsrl.py --config-name=can $ADS steer.k=4 seed=$s name=k4_s$s > "$OUT/k4_s$s.log" 2>&1 & PIDS+=($!); done
rc=0; for p in "${PIDS[@]}"; do wait $p; e=$?; echo "[$(date +%T)] pid $p exit $e after $(( $(date +%s) - t0 ))s"; [ $e -eq 0 ] || rc=1; done
[ $rc -eq 0 ] || { echo "GATE_FAIL a training run crashed (see $OUT)"; exit 1; }

echo "== [3/3] gate =="
mkdir -p results/chain/s0_regression
for r in k0_s1 k0_s2 k0_s3 k4_s1 k4_s2; do cp "$SCR/adsrl/can/$r/eval_summary.csv" "results/chain/s0_regression/$r.csv"; done
python scripts/chain/gate_regression.py results/chain/s0_regression || { echo "GATE_FAIL regression"; exit 1; }
echo "STAGE0_OK in $(( $(date +%s) - t0 ))s"
