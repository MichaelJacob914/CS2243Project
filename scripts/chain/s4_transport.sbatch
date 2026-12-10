#!/bin/bash
#SBATCH --job-name=s4_transport
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_h200,gpu,gpu_requeue
#SBATCH --constraint=h200|h100|a100
#SBATCH --exclude=holygpu8a12204
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
# Stage 4: the missing control for the transport sample-efficiency result (exp10: k3/k5 reach 0.8 in ~4.5-5M env
# steps, k0 in ~6.2M, 3 seeds). One CUDA MPS pack on one GPU:
#   sphere_s1..3  step 0 with the agent noise rescaled to the length of a normal start noise (does fixing the noise
#                 size at step 0 give the same speed-up as steering at step 3-5?)
#   k0_s1         standard DSRL, one seed: checks that this checkout reproduces exp10's k0 seed-1 curve, so the
#                 sphere runs can be read against exp10's k0/k3/k5 (report/assets/data/transport_seeds_curves.json)
# Same settings as exp10 (scripts/slurm/exp3_wave1.sbatch): K=20, n_eval_envs=10, 200 episodes per eval every 256k
# env steps, replay buffer 500k chunks. 7M env steps covers every 0.8 crossing of exp10's k0 seeds.
#   sbatch scripts/chain/s4_transport.sbatch
# Resumable: a requeue or a resubmission continues every run from its latest.pt (saved every eval and every 30 min);
# finished runs exit at once.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
SCR=$RUNS_ROOT/chain/s4_transport; OUT=logs/chain/s4_transport_${SLURM_JOB_ID}; mkdir -p "$SCR" "$OUT"
echo "git: $(git rev-parse HEAD) host: $(hostname) restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv
export ADSRL_RUNS_PER_GPU=4
export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS daemon started"; trap 'echo quit | nvidia-cuda-mps-control' EXIT
else echo "!! MPS daemon failed: runs will be time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
COMMON="--config-name=transport env.n_eval_envs=10 wandb.mode=offline log_dir=$SCR resume=true checkpoint_every_min=30"
COMMON="$COMMON steer.mode=fixed steer.k=0 train.total_timesteps=${S4_STEPS:-7000000} eval_dump_every=5 ${S4_EXTRA:-}"
declare -A ARGS=([sphere_s1]="seed=1 steer.param=sphere" [sphere_s2]="seed=2 steer.param=sphere"
                 [sphere_s3]="seed=3 steer.param=sphere" [k0_s1]="seed=1")
t0=$(date +%s); PIDS=(); NAMES=()
for name in sphere_s1 sphere_s2 sphere_s3 k0_s1; do
  python train_adsrl.py $COMMON ${ARGS[$name]} name=$name >> "$OUT/$name.log" 2>&1 &
  PIDS+=($!); NAMES+=($name)
done
rc=0
for i in "${!PIDS[@]}"; do wait ${PIDS[$i]}; e=$?; echo "[$(date +%T)] ${NAMES[$i]} exit $e after $(( $(date +%s) - t0 ))s"; [ $e -eq 0 ] || rc=1; done
mkdir -p results/chain/s4_transport/runs
for n in "${NAMES[@]}"; do cp "$SCR/adsrl/transport/$n/eval_summary.csv" "results/chain/s4_transport/runs/$n.csv" 2>/dev/null; done
[ $rc -eq 0 ] || { echo "PACK_FAIL at least one run crashed (see $OUT)"; exit 1; }
echo "PACK_OK in $(( $(date +%s) - t0 ))s"
