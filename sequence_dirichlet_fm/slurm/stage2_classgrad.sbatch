#!/bin/bash
#SBATCH --job-name=dfm_classgrad
#SBATCH --account=hankyang_lab
#SBATCH --partition=gpu,gpu_h200,gpu_requeue
#SBATCH --constraint="h200|h100|a100"
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# Class steering by gradient through the clean classifier (a nonlinear target), two forms of the objective.
#   FORM=mean sbatch sequence_dirichlet_fm/slurm/stage2_classgrad.sbatch     FORM=sampled sbatch ...
# One file per arm under $OUT/arms; a restarted or requeued job continues where it stopped.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
FORM=${FORM:?set FORM=mean or FORM=sampled}
OUT=$DATA_ROOT/runs/$USER/sequence_dirichlet_fm/stage2_classgrad_$FORM
echo "host $(hostname)  $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)  form $FORM"
"$DATA_ROOT/venvs/seq/bin/python" -I sequence_dirichlet_fm/sweep_classgrad.py \
    --repo "$DATA_ROOT/src/dirichlet-flow-matching" --workdir "$DATA_ROOT/dfm/workdir" \
    --data "$DATA_ROOT/dfm/data/DeepFlyBrain_data.pkl" --out "$OUT" --results results/sequence_dirichlet_fm \
    --form "$FORM" --n 1000 --batch 500 ${EXTRA:-}
rc=$?
echo "exit $rc" | tee "$OUT/done"
exit $rc
