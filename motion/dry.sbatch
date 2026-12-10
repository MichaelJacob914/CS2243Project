#!/bin/bash
#SBATCH --job-name=gd_dry
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu_test
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Tiny end-to-end check of the stage 1 and stage 2 scripts (a few clips, a few arms) before the real jobs.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY="$DATA_ROOT/venvs/adsrl/bin/python"
OUT=$DATA_ROOT/runs/$USER/motion/dry_$SLURM_JOB_ID
COMMON="--gd-root $DATA_ROOT/src/GaitDynamics --features /n/holylabs/hankyang_lab/Lab/mjammot/gd_features/v1"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rc=0
$PY -I motion/stage1_windows.py $COMMON --exp14 scripts/exp14 --out $OUT --dry 2>&1 | grep --line-buffered -v -E "Warning|warnings.warn"; [ ${PIPESTATUS[0]} -eq 0 ] || rc=1
for task in speed force; do
  $PY -I motion/stage2_sweep.py $COMMON --out $OUT --task $task --seed 0 --dry 2>&1 | grep --line-buffered -v -E "Warning|warnings.warn"; [ ${PIPESTATUS[0]} -eq 0 ] || rc=1
done
ls -la $OUT
echo "exit $rc"
exit $rc
