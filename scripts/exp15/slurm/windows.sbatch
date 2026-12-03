#!/bin/bash
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# Critical-window measurement (no training) for a list of policies, then the summary table.
# Env: CONFIGS = "task K" pairs separated by ";" (e.g. "can 8; square 8; transport 20"), NSTATES (default 100),
#      SET (subdir of $WINDOWS_OUT, default main). Tasks: see scripts/exp15/tasks.py (robomimic, DPPO configs,
#      DPPO zoo "<run>@<state>", Diffusion Policy "dp:<task>_<arch>"). Resumable: finished states are skipped.
# Study sets: main = lift/can/square K8+K20, transport K20; extra = DPPO-config tasks K20 (+ K8 per suite);
#             zoo = every line of zoo_urls.txt at K20 (CONFIGS=zoo); dp = Diffusion Policy checkpoints at K8/K20.
source scripts/exp15/slurm/env.sh
SET=${SET:-main}; OUT=$WINDOWS_OUT/$SET
if [ "$CONFIGS" = zoo ]; then
  CONFIGS=$(while read rel url; do d=$(echo $rel | cut -d/ -f2); case $d in *_0) continue;; esac
            st=$(basename $rel .pt); echo -n "${rel%%/*}@${st#state_} 20;"; done < scripts/exp15/zoo_urls.txt)
fi
IFS=';' read -ra CS <<< "$CONFIGS"
for c in "${CS[@]}"; do
  set -- $c; [ -z "$1" ] && continue
  $PY scripts/exp15/measure_windows.py --task "$1" --ddim_steps $2 --n_states ${NSTATES:-100} --out "$OUT/${1#dp:}_K$2" \
    || echo "FAILED $1 K$2"
done
$PY scripts/exp15/summarize_windows.py $OUT
