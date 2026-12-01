#!/bin/bash
# Submit the stage 2 sweep: both rewards x 7 steering steps x 3 seeds on one avoidance policy, as 6 packs of 7 runs,
# then a summary job. Each pack waits for the jobs given in DEPEND (e.g. the stage 0 gate and the stage 2 prep job).
#   DEPEND=65175914:65177914 bash scripts/chain/s2_launch.sh m1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SET=${1:-m1}; KS=${KS:-"0 4 8 12 15 17 19"}; TASKS=${TASKS:-"route5 gate"}; SEEDS=${SEEDS:-"1 2 3"}
dep=${DEPEND:+--dependency=afterok:$DEPEND}
ids=()
for task in $TASKS; do for seed in $SEEDS; do
  specs=(); for k in $KS; do specs+=("$task:$k:$seed"); done
  id=$(sbatch --parsable $dep --job-name=s2_${task}_s$seed scripts/chain/s2_sweep.sbatch "$SET" "${specs[@]}")
  echo "pack $task seed $seed: job $id"; ids+=("$id")
done; done
all=$(IFS=:; echo "${ids[*]}")
sid=$(sbatch --parsable --dependency=afterany:$all --job-name=s2_summary --account=hankyang_lab --partition=shared,sapphire \
  -c 2 --mem=4G -t 00:15:00 --output=logs/slurm/%x_%j.out \
  --wrap "cd $PWD && source scripts/chain/env.sh && env -u MUJOCO_GL -u PYOPENGL_PLATFORM python scripts/chain/summarize_avoid.py $SET")
echo "summary: job $sid (after all packs end)"
echo "$all:$sid" > logs/chain_s2sweep.jobids
