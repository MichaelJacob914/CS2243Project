#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp35: GR00T N1.5 DSRL at flow step k on RoboCasa365 (train_adsrl_gr00t.py). RUNS: ";"-separated "TASK|K|SEED"
# (K = a: adaptive k), one
# process each on the job's one GPU (GR00T ~10 GB + 7 EGL envs ~12 GB per process: two processes need an 80 GB GPU,
# cc9.0). 8 CPUs per process (7 env workers + the learner). Each run resumes from <logdir>/checkpoint.pt, so a
# requeue continues; a finished run exits at once. EXTRA is appended to every run's arguments; SUFFIX (e.g. _b1) is
# appended to every run name, so runs with different EXTRA get their own logdir and log.
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 USE_TF=0 PYTHONPATH=$PWD
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
CK=$R/ckpt/gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000
mkdir -p logs/exp35
if [ -n "${PRETEST:-}" ]; then $R/venv-gr00t/bin/python $PRETEST || exit 1; fi
IFS=';' read -ra SPECS <<< "$RUNS"
pids=()
for spec in "${SPECS[@]}"; do
  IFS='|' read -r T K SD <<< "$spec"
  name=${T}_k${K}_s${SD}${SUFFIX:-}
  if [ "$K" = a ]; then kargs="--mode adaptive"; else kargs="--k $K"; fi  # K = a: adaptive k (HybridSACAgent)
  $R/venv-gr00t/bin/python train_adsrl_gr00t.py --task $T $kargs --seed $SD --model_path $CK \
    --logdir $R/exp35/runs/$name ${EXTRA:-} >> logs/exp35/${name}.log 2>&1 &
  pids+=($!)
  echo "run $name pid $!"
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
for spec in "${SPECS[@]}"; do IFS='|' read -r T K SD <<< "$spec"; tail -2 logs/exp35/${T}_k${K}_s${SD}${SUFFIX:-}.log; done
# Infrastructure (2026-12-20): EGL render aborts (robosuite read_pixels, "Fatal Python error: Aborted") kill every env
# worker on a node at once and end the job FAILED, which Slurm does not requeue. Runs resume, so requeue ourselves, at
# most 3 times per job (SLURM_RESTART_COUNT), so a deterministic failure still surfaces.
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
