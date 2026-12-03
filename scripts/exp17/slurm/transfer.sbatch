#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp17 transfer: zero-shot evals of trained pi0.5 DSRL agents on other LIBERO-PRO tasks (train_adsrl_pi0.py
# --eval_only 1 --transfer_suite --transfer_task; stoch 50 eps + det one per init state, fixed eval seed), written to
# <run>/eval_transfer_<suite>_t<task>.csv. EVALS: "#"-separated GPU lists, each a ";"-separated sequence of
# "SUITE|TASKS|K|SEED|TARGET_SUITE|TARGET_TASK" (source run as in pack_train.sbatch). Done evals are skipped, so a
# requeued job continues. RUNS_SUB (exp17), STEPS/EVERY must match the source run (multi-task: 1200000/150000).
source scripts/exp15/slurm/env.sh
export RUNS_SUB=${RUNS_SUB:-exp17} PI05
mkdir -p logs/exp17/transfer
[ -n "$EVALS_FILE" ] && EVALS=$(cat $EVALS_FILE)  # long lists: written by scripts/exp17/transfer_list.py
IFS='#' read -ra GPUS <<< "$EVALS"
for list in "${GPUS[@]}"; do
  srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=8 --mem=48G bash -c '
    IFS=";" read -ra ITEMS <<< "$0"
    for it in "${ITEMS[@]}"; do
      IFS="|" read -r S T K SD TS TT <<< "$it"
      set -- $T; if [ $# -gt 1 ]; then TT_=mt${T// /-}; else TT_=t$1; fi
      d=$PI05/adsrl_runs/$RUNS_SUB/pi05_${S}_${TT_}_qf10_k${K}_xtfull_lf3_abase_b2.5_s${SD}
      f=$d/eval_transfer_${TS}_t${TT}.csv
      if [ -f $f ] && [ $(grep -c ",det," $f) -ge 1 ]; then echo "done $it"; continue; fi
      echo "eval $it"
      SUITE=$S TASKS="$T" K=$K SEED=$SD EXTRA="--eval_only 1 --transfer_suite $TS --transfer_task $TT" \
        bash scripts/exp15/slurm/pi05_train.sbatch > logs/exp17/transfer/${S}_${TT_}_k${K}_s${SD}__${TS}_t${TT}.log 2>&1 || echo "FAILED $it"
    done' "$list" &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
