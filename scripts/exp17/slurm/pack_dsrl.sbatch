#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
# exp17 gap study: up to 4 robomimic DSRL arms (scripts/exp15/slurm/dsrl_arm.sbatch) packed in one 4-GPU job, one GPU
# each. RUNS: ";"-separated "POLICY|ARM|SEED" (POLICY td20 or dp:<name>; ARM k<k> or adaptive). STEPS as in
# dsrl_arm.sbatch (2M). Each arm resumes from its own checkpoint (resume=true, hourly), so a requeued pack continues.
# Measured (exp15, seed 1): 2M env steps ~36-40 h on one GPU. The job exits non-zero if any arm failed.
source scripts/exp15/slurm/env.sh
IFS=';' read -ra SPECS <<< "$RUNS"
for spec in "${SPECS[@]}"; do
  IFS='|' read -r POL ARM SD <<< "$spec"
  echo "arm: policy=$POL arm=$ARM seed=$SD"
  POLICY=$POL ARM=$ARM SEED=$SD srun --exact --ntasks=1 --gres=gpu:1 --cpus-per-task=6 --mem=48G \
    bash scripts/exp15/slurm/dsrl_arm.sbatch &
  pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait $p || fail=1; done
exit $fail
