#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp27b: the frozen two-probe rule on the MC-critic cells, N <= 16 (frozen scope) and N <= 32 (extension), with
# bootstrap intervals.
source scripts/exp15/slurm/env.sh
$PY_D3IL scripts/exp24/probe_rule.py --energies "MC critic" --boot 1000 > figures/exp27/probe_rule_n16.txt 2>&1
$PY_D3IL scripts/exp24/probe_rule.py --energies "MC critic" --max_n 32 --boot 1000 > figures/exp27/probe_rule_n32.txt 2>&1
echo DONE
