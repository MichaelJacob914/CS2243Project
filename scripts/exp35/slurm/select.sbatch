#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp35 value-guided selection (scripts/exp35/eval_select.py), evaluation only. RUNGROUPS: ";"-separated groups of
# space-separated run names (under $R/exp35/runs); one process per group on the job's one GPU (two need an 80 GB GPU),
# 8 CPUs each. Each group writes its own CSV; finished (run, cand, N) rows are skipped, so a requeue continues.
set -uo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 USE_TF=0 PYTHONPATH=$PWD
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
CK=$R/ckpt/gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000
mkdir -p logs/exp35 $R/exp35/select
IFS=';' read -ra RGRPS <<< "$RUNGROUPS"
pids=(); gi=0
for g in "${RGRPS[@]}"; do
  dirs=(); for r in $g; do dirs+=("$R/exp35/runs/$r"); done
  $R/venv-gr00t/bin/python scripts/exp35/eval_select.py --runs "${dirs[@]}" --model_path $CK \
    --cands ${CANDS:-gauss actor} --N ${NS:-8} --out $R/exp35/select/${TAG}_g${gi}.csv \
    >> logs/exp35/select_${TAG}_g${gi}.log 2>&1 &
  pids+=($!); gi=$((gi+1))
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
# Infrastructure (2026-12-20): EGL render aborts (robosuite read_pixels, "Fatal Python error: Aborted") kill every env
# worker on a node at once and end the job FAILED, which Slurm does not requeue. Runs resume, so requeue ourselves, at
# most 3 times per job (SLURM_RESTART_COUNT), so a deterministic failure still surfaces.
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
