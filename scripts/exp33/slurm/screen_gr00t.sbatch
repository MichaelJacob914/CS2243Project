#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp33 base screen: GR00T N1.5 (CK = pretraining checkpoint-80000 by default) on RoboCasa365 (target split).
# The policy is ~22% of an episode's wall time (2 envs, timing 2026-12-16), so one GPU serves several eval processes:
# one process per task set in SETS, each with NENV async envs; NEP episodes per task. Per-task stats.json; finished
# tasks are skipped on rerun. Request ~NENV+1 CPUs per process.
# GPU memory (measured 2026-12-17, job 3131732): one process with 7 envs uses ~22 GB (policy ~10 GB + EGL rendering),
# so two processes need an 80 GB GPU (--constraint=cc9.0, H100/H200: only on kempner_requeue); on kempner (A100-40GB
# only) run one process per job (SETS=one set).
# TASKS="EnvA EnvB ...": evaluate these env names in one process instead of SETS (the log is named after SETS=custom).
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl HF_HUB_OFFLINE=1 USE_TF=0
export TMPDIR=/scratch/$USER-$SLURM_JOB_ID; mkdir -p $TMPDIR; trap "rm -rf $TMPDIR" EXIT
CK=${CK:-$R/ckpt/gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000}
pids=()
[ -n "${TASKS:-}" ] && SETS=custom
for set in ${SETS:-atomic_seen composite_seen}; do
  sel="--task_set $set"; [ "$set" = custom ] && sel="--tasks $TASKS"
  $R/venv-gr00t/bin/python scripts/exp33/gr00t_robocasa_eval.py --model_path $CK --split target $sel \
    --n_episodes ${NEP:-20} --n_envs ${NENV:-7} --out_dir $R/evals/${TAG:-screen_pretrain80k} \
    > logs/exp33/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_$set.log 2>&1 &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
grep -h "\[result\]\|\[timing\]" logs/exp33/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_*.log
[ $fail = 0 ] && echo DONE
exit $fail
