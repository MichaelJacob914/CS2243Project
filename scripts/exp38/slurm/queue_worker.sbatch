#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp38: one GPU working through a queue file (QUEUE) of robocasa_guidance.py argument lines or "sh <command>" lines,
# as train_ngpu.sbatch's GQUEUE worker; exits after a pass with nothing left to run. Done / failed markers in
# $QUEUE.done/<md5>[.failed]; robocasa_guidance.py resumes per condition, so a requeued job continues.
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
R=$S/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_enable_command_buffer= OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
mkdir -p logs/exp38 $QUEUE.done
while true; do
  ran=0
  while IFS= read -r line; do
    [ -z "$line" ] && continue
    h=$(echo -n "$line" | md5sum | cut -c1-16); { [ -e $QUEUE.done/$h ] || [ -e $QUEUE.done/$h.failed ]; } && continue
    echo "[queue] $(date +%H:%M): $line"
    if [ "${line:0:3}" = "sh " ]; then cmd=(bash -c "${line:3}")
    else cmd=($R/venv-pi05-robocasa/bin/python scripts/exp38/robocasa_guidance.py $line); fi
    if "${cmd[@]}" < /dev/null >> logs/exp38/queue_$SLURM_JOB_ID.log 2>&1; then echo "$line" > $QUEUE.done/$h; ran=1
    else echo "$line" > $QUEUE.done/$h.failed; echo "[queue] failed: $line"; fi
  done < $QUEUE
  [ $ran -eq 0 ] && break
done
echo "queue empty"
