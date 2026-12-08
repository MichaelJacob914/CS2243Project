#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp25 gate scripts on CPU: $GATE (path) with $GATE_ARGS.
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1
$PY_D3IL $GATE $GATE_ARGS
