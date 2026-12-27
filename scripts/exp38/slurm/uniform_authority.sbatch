#!/bin/bash
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/slurm/%x_%j.out
# exp38 P-C: one noise-authority protocol for every LIBERO-side DSRL setting (scripts/exp15/pi05_windows.py, B 8 x C 16,
# 40 states, the same state seeds as exp15/16/36). New: --w lowfreq (the DSRL agent's z: lowfreq_noise, 3 modes) and
# --exec_dsrl 10 (the DSRL runs' query_freq 10); the per-k within-x_T variance V is saved, so both the open fraction and
# V(k) / V(0) (exp38 control_authority's definition) can be read. One GPU, sequential; finished states are skipped, so a
# requeued job continues.
#   pi0.5: lowfreq on the DSRL k-sweep tasks (L90 #14 #28 #77, L10 #8, LIBERO-Plus obj_r324, goal_c296). Its chunk is
#          10 steps, so the existing full-noise 'action' feature already is the executed part.
#   SmolVLA: lowfreq and full on SMOLVLA_SUITES (default obj_r324 and goal_c296, its earlier window tasks; its DSRL
#            tasks are goal_c59 and obj_r412). Its existing exec feature is 5 of the 10 executed steps.
# PARTS (default "pi05 smolvla") selects the model blocks.
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
S=/n/netscratch/qianqian_lab/Lab/mgjacob
PI05=$S/pi05
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
echo "host $(hostname) job $SLURM_JOB_ID gpu $(/usr/bin/nvidia-smi --query-gpu=name --format=csv,noheader)"
fail=0
PARTS=${PARTS:-pi05 smolvla}
SMOLVLA_SUITES=${SMOLVLA_SUITES:-plus:obj_r324 plus:goal_c296}
[[ " $PARTS " == *" pi05 "* ]] && { (
  export OPENPI_DATA_HOME=$PI05/openpi_cache LIBERO_CONFIG_PATH=$PI05/.libero XLA_PYTHON_CLIENT_MEM_FRACTION=0.8
  P="$PI05/.venv-pi05/bin/python scripts/exp15/pi05_windows.py --w lowfreq --exec_dsrl 10 --out $PI05/exp38_uniform/lowfreq"
  $P --suite libero_90 --tasks 14 28 77 && $P --suite libero_10 --tasks 8 && \
  $P --suite plus:obj_r324 --tasks 0 && $P --suite plus:goal_c296 --tasks 0
) || fail=1; }
[[ " $PARTS " == *" smolvla "* ]] && { (
  export HF_HOME=$S/smolvla/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
  P="$S/smolvla/.venv/bin/python scripts/exp15/pi05_windows.py --model smolvla --exec_dsrl 10 --tasks 0"
  for w in lowfreq full; do
    for s in $SMOLVLA_SUITES; do $P --w $w --suite $s --out $S/smolvla/exp38_uniform/$w || exit 1; done
  done
) || fail=1; }
echo "done fail=$fail"
exit $fail
