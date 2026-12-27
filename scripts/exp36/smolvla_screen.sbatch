#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp36: SmolVLA (HuggingFaceVLA/smolvla_libero, adsrl_smolvla.policy) on LIBERO-Plus. First the sampler parity check
# (steered k0 with w = x_T == lerobot sample_actions; deterministic, so a failure stops the job without requeue), then
# base success over 50 init states for: the plain twins of the two pi0.5 steering tasks and the 15 stage-2 level-5
# variants (scripts/exp36/stage2_variants.json), as pi0.5's stage 2 (k0, full Gaussian noise, query_freq $QF).
# Rows flushed, finished rows skipped (requeue-safe).
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
PY=$S/smolvla/.venv/bin/python
export HF_HOME=$S/smolvla/hf HF_HUB_OFFLINE=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl TOKENIZERS_PARALLELISM=false
OUT=$S/smolvla/exp36; QF=${QF:-10}
mkdir -p $OUT logs/exp36
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader) qf $QF"
OBJ=pick_up_the_bbq_sauce_and_place_it_in_the_basket_view_0_0_100_0_0_initstate_0
GOAL=push_the_plate_to_the_front_of_the_stove_view_0_0_100_0_0_initstate_0
$PY scripts/exp36/plus_screen.py --model smolvla --parity --suite libero_object --variants $OBJ --episodes 12 --n_envs 12 \
  --out $OUT/parity.csv >> logs/exp36/smolvla_parity.log 2>&1 || { tail -20 logs/exp36/smolvla_parity.log; exit 1; }
tail -3 logs/exp36/smolvla_parity.log
fail=0
for SU in libero_object libero_goal libero_spatial libero_10; do
  V=$($PY -c "import json; print(' '.join(json.load(open('scripts/exp36/stage2_variants.json'))['$SU']))")
  [ $SU = libero_object ] && V="$OBJ $V"
  [ $SU = libero_goal ] && V="$GOAL $V"
  $PY scripts/exp36/plus_screen.py --model smolvla --suite $SU --variants $V --episodes 50 --n_envs 12 --query_freq $QF \
    --out $OUT/stage2_qf${QF}_$SU.csv >> logs/exp36/smolvla_stage2_$SU.log 2>&1 || fail=1
done
# Infrastructure (2026-12-20): EGL render aborts end jobs FAILED; rows are flushed, so requeue (at most 3 times).
if [ $fail -ne 0 ] && [ "${SLURM_RESTART_COUNT:-0}" -lt 3 ]; then
  echo "failure on $(hostname): self-requeue (restart ${SLURM_RESTART_COUNT:-0})"; scontrol requeue $SLURM_JOB_ID; fi
exit $fail
