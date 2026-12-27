#!/bin/bash
# exp38: once the full-Jacobian toaster guidance step (login-node srun pid $1) exits, run in e38-p12 (job $2), one at
# a time (a second GPU process next to P12's two runs and the guidance OOMs the H100): the identity-Jacobian guidance
# set, then the factor probes F1 / F2 (they resume: finished states are skipped).
while kill -0 "$1" 2>/dev/null; do sleep 120; done
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
srun --overlap --jobid="$2" --ntasks=1 --cpus-per-task=4 bash scripts/exp38/slurm/guidance_step.sh \
  --task PickPlaceToasterToCounter --n_envs 4 --pos_scale 0.01124 --full_jacobian 0 \
  --conditions k9:640 k0:640 all:64 --out $R/exp38/guidance_ident_toaster >> logs/exp38/guidance_ident_toaster.log 2>&1
srun --overlap --jobid="$2" --ntasks=1 --cpus-per-task=2 bash scripts/exp38/slurm/factor_probe.sh \
  >> logs/exp38/factor_probe_srun.log 2>&1
