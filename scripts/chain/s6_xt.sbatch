#!/bin/bash
#SBATCH --job-name=s6_xt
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
#SBATCH --mem=160G
#SBATCH --time=3-00:00:00
#SBATCH --requeue
# Stage 6: is the Tool Hang step-3 speed-up the step, or what the agent sees? With xT_inputs=auto the step-3
# agent sees x_T (the start of the base's own sample) and the step-0 agent does not. Three arms per seed in one
# CUDA MPS pack on one GPU, same base, settings and seeds as stage 3 (scripts/chain/s3_sweep.sbatch):
#   k0xt     step 0 that also sees x_T (xT_inputs=actor_noise_critic); x_T does not change its action
#   k0kick   step 0 kick: decodes DDIM(x_T + w), so it sees x_T and acts relative to the base's sample
#   k3blind  step 3 that cannot see x_T (xT_inputs=none, +steer.xT_blind=true); x_T still shapes its action
# Compared against stage 3's k0 (blind step 0) and k3 (seeing step 3) by scripts/chain/summarize_xt.py.
#   sbatch --job-name=s6_xt_s<seed> scripts/chain/s6_xt.sbatch <seed>
# Resumable: a requeue or a resubmission continues every run from its latest.pt (saved every eval and every 30 min).
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
SEED=${1:?seed}
SCR=$RUNS_ROOT/chain/s6_xt; OUT=logs/chain/s6_xt_s${SEED}_${SLURM_JOB_ID}; mkdir -p "$SCR" "$OUT"
SEL=$(readlink -f "$DATA_ROOT/dppo_log/robomimic-pretrain/tool_hang/selected.pt") || { echo "S6_FAIL no selected.pt"; exit 1; }
echo "git: $(git rev-parse HEAD) (dirty: uncommitted xT_blind flag) host: $(hostname) seed: $SEED base: $SEL restart: ${SLURM_RESTART_COUNT:-0}"
nvidia-smi --query-gpu=name,memory.total --format=csv
export ADSRL_RUNS_PER_GPU=3
export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/pipe" CUDA_MPS_LOG_DIRECTORY="/tmp/mps_${SLURM_JOB_ID}/log"
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
if nvidia-cuda-mps-control -d; then echo "MPS daemon started"; trap 'echo quit | nvidia-cuda-mps-control' EXIT
else echo "!! MPS daemon failed: runs will be time-sliced"; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi
COMMON="--config-name=tool_hang wandb.mode=offline log_dir=$SCR resume=true steer.mode=fixed seed=$SEED eval_dump_every=5 ${S6_EXTRA:-}"
declare -A ARMS=([k0xt]="steer.k=0 steer.xT_inputs=actor_noise_critic"
                 [k0kick]="steer.k=0 steer.param=kick"
                 [k3blind]="steer.k=3 steer.xT_inputs=none +steer.xT_blind=true")
t0=$(date +%s); PIDS=(); NAMES=()
for arm in k0xt k0kick k3blind; do
  name=${arm}_s$SEED
  python train_adsrl.py $COMMON ${ARMS[$arm]} name=$name >> "$OUT/$name.log" 2>&1 &
  PIDS+=($!); NAMES+=($name)
done
rc=0
for i in "${!PIDS[@]}"; do wait ${PIDS[$i]}; e=$?; echo "[$(date +%T)] ${NAMES[$i]} exit $e after $(( $(date +%s) - t0 ))s"; [ $e -eq 0 ] || rc=1; done
mkdir -p results/chain/s6_xt/runs
for n in "${NAMES[@]}"; do cp "$SCR/adsrl/tool_hang/$n/eval_summary.csv" "results/chain/s6_xt/runs/$n.csv" 2>/dev/null; done
[ $rc -eq 0 ] || { echo "PACK_FAIL at least one run crashed (see $OUT)"; exit 1; }
echo "PACK_OK in $(( $(date +%s) - t0 ))s"
