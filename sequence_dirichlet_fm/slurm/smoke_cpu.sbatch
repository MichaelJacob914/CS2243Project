#!/bin/bash
#SBATCH --job-name=dfm_smoke
#SBATCH --account=hankyang_lab
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# CPU smoke test of sequence_dirichlet_fm/ at tiny size (no GPU): formulas, sampler, then both stages end to end.
#   sbatch sequence_dirichlet_fm/slurm/smoke_cpu.sbatch [real]      (from the repository root)
# Without "real" the data file is a stand-in with random sequences (code paths only; numbers that depend on the
# data mean nothing). The strength grids here are wide on purpose: they show where each mechanism saturates.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
PY="$DATA_ROOT/venvs/seq/bin/python -I"
REPO=$DATA_ROOT/src/dirichlet-flow-matching
WORK=$DATA_ROOT/dfm/workdir
OUT=$DATA_ROOT/runs/$USER/sequence_dirichlet_fm/smoke_$SLURM_JOB_ID
mkdir -p "$OUT"
if [ "${1:-fake}" = real ]; then DATA=$DATA_ROOT/dfm/data/DeepFlyBrain_data.pkl; FAKE=""; else DATA=$OUT/standin.pkl; FAKE="--make-fake $DATA"; fi
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
rc=0
$PY sequence_dirichlet_fm/smoke.py --repo "$REPO" --workdir "$WORK" $FAKE || rc=1
echo "== stage 2, tiny =="
$PY sequence_dirichlet_fm/sweep_steering.py --repo "$REPO" --workdir "$WORK" --data "$DATA" --out "$OUT/sweep" \
    --device cpu --n 16 --batch 16 --classes 35 --k-fracs 0,0.4,0.8 \
    --gc-strengths 1,16,256,4096 --cfg-strengths 3,27 --paper-check 16 || rc=1
echo "== stage 1, tiny =="
$PY sequence_dirichlet_fm/measure_windows.py --repo "$REPO" --workdir "$WORK" --data "$DATA" --out "$OUT/windows" \
    --device cpu --n-chain 32 --n-base 8 --n-regen 4 --step-stride 33 --batch 32 || rc=1
ls -l "$OUT" "$OUT/sweep" "$OUT/windows"
echo "exit $rc"
exit $rc
