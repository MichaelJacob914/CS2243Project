#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 (multi-GPU variant of train.sbatch, 2026-12-23): run i of RUNS gets GPU i mod NGPU, so a 2-GPU A100-40GB
# kempner job holds two runs (one pi0.5 process per 40 GB GPU). Otherwise identical to train.sbatch.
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
NGPU=$(/usr/bin/nvidia-smi -L | wc -l); i=0
pids=()
for spec in "${SPECS[@]}"; do
  IFS='|' read -r T K SD <<< "$spec"
  name=${T}_k${K}_s${SD}${SUFFIX:-}
  if [ "$K" = a ]; then kargs="--mode adaptive"; else kargs="--k $K"; fi
  CUDA_VISIBLE_DEVICES=$((i % NGPU)) $R/venv-pi05-robocasa/bin/python train_adsrl_gr00t.py --policy pi05 --model_path none --task $T $kargs --seed $SD \
    --logdir $R/exp38/runs/$name ${EXTRA:-} >> logs/exp38/${name}.log 2>&1 &
  pids+=($!)
  echo "run $name pid $! gpu $((i % NGPU))"; i=$((i + 1))
done
# GQUEUE (optional): a file of robocasa_guidance.py argument lines. When the job has more GPUs than runs, the next GPU
# works through the queue while the runs train (a line starting with "sh " is a bash command instead of guidance args): each line not yet done ($GQUEUE.done/<md5 of the line>) runs to
# completion (robocasa_guidance.py resumes per condition; a failed line is marked <md5>.failed and skipped), and the file is re-read every 5 min, so lines can be added.
# The worker is stopped when the training runs end.
if [ -n "${GQUEUE:-}" ] && [ "$NGPU" -gt "$i" ]; then
  ( mkdir -p $GQUEUE.done
    while true; do
      ran=0
      while IFS= read -r line; do
        [ -z "$line" ] && continue
        h=$(echo -n "$line" | md5sum | cut -c1-16); { [ -e $GQUEUE.done/$h ] || [ -e $GQUEUE.done/$h.failed ]; } && continue
        echo "[gqueue] $(date +%H:%M) gpu $i: $line"
        if [ "${line:0:3}" = "sh " ]; then cmd=(bash -c "${line:3}")
        else cmd=($R/venv-pi05-robocasa/bin/python scripts/exp38/robocasa_guidance.py $line); fi
        if CUDA_VISIBLE_DEVICES=$i "${cmd[@]}" < /dev/null >> logs/exp38/gqueue_$SLURM_JOB_ID.log 2>&1; then echo "$line" > $GQUEUE.done/$h; ran=1
        else echo "$line" > $GQUEUE.done/$h.failed; echo "[gqueue] failed: $line"; fi
      done < $GQUEUE
      [ $ran -eq 0 ] && sleep 300
    done ) &
  gq=$!
fi
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
[ -n "${gq:-}" ] && pkill -P $gq; [ -n "${gq:-}" ] && kill $gq 2>/dev/null
for spec in "${SPECS[@]}"; do IFS='|' read -r T K SD <<< "$spec"; tail -2 logs/exp38/${T}_k${K}_s${SD}${SUFFIX:-}.log; done
# Same EGL-abort self-requeue as exp35 (at most 3 restarts per job).
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
