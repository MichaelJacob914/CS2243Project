#!/bin/bash
#SBATCH --job-name=dfm_calib
#SBATCH --account=hankyang_lab
#SBATCH --partition=test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
# CPU check of the strength grids of the GC goal (both conversions) and of strong classifier-free guidance,
# 32 seeds, three windows + every step. Data file: argument 1 (default: the stand-in of an earlier smoke run;
# only the k-mer / Frechet references depend on it, the gain and Hamming columns do not).
#   sbatch sequence_dirichlet_fm/slurm/calib_cpu.sbatch <data.pkl>
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
DATA_ROOT=/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243
OUT=$DATA_ROOT/runs/$USER/sequence_dirichlet_fm/calib_$SLURM_JOB_ID
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
"$DATA_ROOT/venvs/seq/bin/python" -I sequence_dirichlet_fm/sweep_steering.py \
    --repo "$DATA_ROOT/src/dirichlet-flow-matching" --workdir "$DATA_ROOT/dfm/workdir" --data "$1" --out "$OUT" \
    --device cpu --n 32 --batch 32 --classes 2,16 --k-fracs 0,0.4,0.8 \
    --gc-strengths 0.0001,0.001,0.01,0.1 --gcflat-strengths 0.1,1,10,100 --cfg-strengths 1,9,81
rc=$?
echo "exit $rc"
exit $rc
