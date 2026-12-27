#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp38: pi0.5 (RoboCasa365 multitask checkpoint) DSRL at flow step k, exp35's trainer and recipe
# (train_adsrl_gr00t.py --policy pi05, SAC agent on the GPU). RUNS: ";"-separated "TASK|K|SEED", one process each on
# the job's one GPU. Each run resumes from <logdir>/checkpoint.pt; a finished run exits at once. EXTRA is appended to
# every run's arguments; SUFFIX to every run name. Env vars: JAX on a shared GPU without preallocation or command
# buffers (exp38 smoke notes).
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
R=$S/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_enable_command_buffer= OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
mkdir -p logs/exp38
IFS=';' read -ra SPECS <<< "$RUNS"
pids=()
for spec in "${SPECS[@]}"; do
  IFS='|' read -r T K SD <<< "$spec"
  name=${T}_k${K}_s${SD}${SUFFIX:-}
  if [ "$K" = a ]; then kargs="--mode adaptive"; else kargs="--k $K"; fi
  $R/venv-pi05-robocasa/bin/python train_adsrl_gr00t.py --policy pi05 --model_path none --task $T $kargs --seed $SD \
    --logdir $R/exp38/runs/$name ${EXTRA:-} >> logs/exp38/${name}.log 2>&1 &
  pids+=($!)
  echo "run $name pid $!"
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
for spec in "${SPECS[@]}"; do IFS='|' read -r T K SD <<< "$spec"; tail -2 logs/exp38/${T}_k${K}_s${SD}${SUFFIX:-}.log; done
# Same EGL-abort self-requeue as exp35 (at most 3 restarts per job).
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
