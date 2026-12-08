#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp24 gates on D3IL Avoid: GATE = gate_iselect (default) or gate_hybrid, GATE_ARGS its arguments.
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p logs/exp24
$PY_D3IL scripts/exp24/${GATE:-gate_iselect}.py ${GATE_ARGS:---policy avoid_m1 --mode 5} 2>&1 | tee logs/exp24/${GATE:-gate_iselect}.log
exit ${PIPESTATUS[0]}
