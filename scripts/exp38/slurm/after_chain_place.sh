#!/bin/bash
# exp38: after the chain pid $1 exits, run the "place" guidance set on the toaster in e38-p12 (job $2), full Jacobian.
while kill -0 "$1" 2>/dev/null; do sleep 120; done
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
srun --overlap --jobid="$2" --ntasks=1 --cpus-per-task=4 bash scripts/exp38/slurm/guidance_step.sh \
  --task PickPlaceToasterToCounter --energy place --n_envs 4 --pos_scale 0.01124 --full_jacobian 1 \
  --conditions base k9:2560 k0:2560 all:256 k5:2560 --out $R/exp38/guidance_place_toaster >> logs/exp38/guidance_place_toaster.log 2>&1
