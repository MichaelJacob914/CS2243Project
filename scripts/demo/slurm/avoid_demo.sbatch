#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# Meeting demo videos (scripts/demo/avoid_demo.py): record the chosen episodes (4 in parallel), then render.
set -e
source scripts/exp15/slurm/env.sh
export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=disable
D=report/meeting-2026-12-08/data; V=report/meeting-2026-12-08/videos
mkdir -p $D $V
CK=/n/netscratch/qianqian_lab/Lab/mgjacob/exp25/dsrl/adsrl/avoiding-m5/m3_g5_k6_s2/checkpoint/final.pt
R="$PY_D3IL scripts/demo/avoid_demo.py record --out $D"
jobs_=(
 "$R --policy avoid_m2 --cond base --episode 3"
 "$R --policy avoid_m2 --cond b0:8 --episode 3"
 "$R --policy avoid_m2 --cond b0:64 --episode 3"
 "$R --policy avoid_m2 --cond b5:64 --episode 3"
 "$R --policy avoid_m2 --cond b0:64 --episode 3 --obstacle_weight 100 --energy_name aligned"
 "$R --policy avoid_m2 --cond b3:64 --episode 3 --obstacle_weight 100 --energy_name aligned"
 "$R --policy avoid_m3 --cond base --episode 3 --value_ckpt $CK --energy_name value"
 "$R --policy avoid_m3 --cond b0:4 --episode 3 --value_ckpt $CK --energy_name value"
 "$R --policy avoid_m3 --cond b0:64 --episode 3 --value_ckpt $CK --energy_name value"
 "$R --policy avoid_m3 --cond b5:64 --episode 3 --value_ckpt $CK --energy_name value"
 "$R --policy avoid_m2 --cond base --episode 11"
 "$R --policy avoid_m2 --cond base --episode 22"
 "$R --policy avoid_m2 --cond base --episode 4"
 "$R --policy avoid_m2 --cond base --episode 0"
 "$PY_D3IL scripts/demo/avoid_demo.py fan --policy avoid_m2 --n 64 --out $D"
)
for c in "${jobs_[@]}"; do
  [ -n "$RENDER_ONLY" ] && continue
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do sleep 1; done
  $c &
done
wait
RD="$PY_D3IL scripts/demo/avoid_demo.py render"
$RD --video $V/1_base_modes.mp4 --suptitle "The frozen policy is multimodal: same start, different gaps (policy m2, no steering)" \
  --runs $D/avoid_m2_g5_attractor_base_e{0,4,11,22}.json --titles "episode 0" "episode 4" "episode 11" "episode 22"
$RD --video $V/2_when_to_branch.mp4 --suptitle "Steer toward gap 5 by branch-and-select (attractor energy, same episode)" \
  --runs $D/avoid_m2_g5_attractor_{base,b0x8,b0x64,b5x64}_e3.json \
  --titles "no steering" "select at step 0, N = 8" "select at step 0, N = 64" "select at step 5, N = 64"
$RD --video $V/3_collision_aware.mp4 --suptitle "Collision-aware energy: still exploited at step 0 when N = 64; branching later fixes it" \
  --runs $D/avoid_m2_g5_aligned_{b0x64,b3x64}_e3.json --titles "select at step 0, N = 64" "select at step 3, N = 64"
$RD --video $V/4_learned_value.mp4 --suptitle "Learned value E = -Q(s, a) (DSRL critic), policy m3: the same law" \
  --runs $D/avoid_m3_g5_value_{base,b0x4,b0x64,b5x64}_e3.json \
  --titles "no steering" "select at step 0, N = 4" "select at step 0, N = 64" "select at step 5, N = 64"
$PY_D3IL scripts/demo/avoid_demo.py fanfig --runs $D/fan_avoid_m2.json --video report/meeting-2026-12-08/figs/fan.png
echo ALL DONE
