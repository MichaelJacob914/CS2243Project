#!/bin/bash
# exp38: re-evaluate finished DSRL checkpoints at a larger episode count (scripts/exp38/eval_checkpoint.py).
# RUNS: ";"-separated run-directory names under $R/exp38/runs. One process per run, spread over the job's GPUs
# round-robin (CUDA_VISIBLE_DEVICES per process), at most $GPUS at a time. EPISODES, MODES, PARITY pass through.
# Reads the run directories; writes only to $OUT. No training, no checkpoint is modified.
#SBATCH --output=logs/slurm/%x_%j.out
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
R=$S/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false \
  XLA_FLAGS=--xla_gpu_enable_command_buffer= OPENPI_DATA_HOME=$S/pi05/openpi_cache JAX_COMPILATION_CACHE_DIR=$S/pi05/jax_cache
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
echo "host $(hostname) job $SLURM_JOB_ID"; /usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader
mkdir -p logs/exp38 "$(dirname "$OUT")"
# write the header once, so parallel processes never race to create the file
[ -f "$OUT" ] || echo "run,task,k,seed,env_steps,mode,success,n,seconds,successes" > "$OUT"
GPUS=$(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)
PY=$R/venv-pi05-robocasa/bin/python
IFS=';' read -ra NAMES <<< "$RUNS"
i=0; fail=0; pids=()
for entry in "${NAMES[@]}"; do
  # an entry is "<run name>" or "<run name>:<modes>", where <modes> overrides $MODES for that run only
  name="${entry%%:*}"; modes="${entry#"$name"}"; modes="${modes#:}"
  gpu=$((i % GPUS))
  CUDA_VISIBLE_DEVICES=$gpu $PY scripts/exp38/eval_checkpoint.py --logdir "$R/exp38/runs/$name" \
    --out "$OUT" --eval_episodes "${EPISODES:-200}" --modes "${modes:-${MODES:-stoch}}" ${PARITY:+--parity} \
    >> logs/exp38/eval_${name}${modes:+_$modes}.log 2>&1 &
  pids+=($!); echo "run $name gpu $gpu pid $!"
  i=$((i + 1))
  if [ $((i % GPUS)) -eq 0 ]; then
    for p in "${pids[@]}"; do wait $p || fail=1; done
    pids=()
  fi
done
for p in "${pids[@]:-}"; do wait $p || fail=1; done
for entry in "${NAMES[@]}"; do n="${entry%%:*}"; m="${entry#"$n"}"; m="${m#:}"
  echo "--- $entry"; tail -3 logs/exp38/eval_${n}${m:+_$m}.log; done
exit $fail
