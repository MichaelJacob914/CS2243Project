#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp33 step 1: clone the RoboCasa365 benchmark code (robocasa, robosuite, robocasa-benchmark forks of Isaac-GR00T and
# openpi) and download the policy weights we need, weights only (no optimizer / train_state):
#   gr00t_n1-5 pretraining/checkpoint-80000 (= leaderboard GR00T N1.5 setting) and target_posttraining/composite_seen,
#   pi05_pretrain_human300/multitask_learning/75000 params. ~30 GB on netscratch. No installs here.
set -euo pipefail
cd /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window
R=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa
mkdir -p $R/src $R/ckpt
export GIT_LFS_SKIP_SMUDGE=1  # the GR00T fork has dead LFS media objects (404); code needs none of them
for repo in robocasa/robocasa ARISE-Initiative/robosuite robocasa-benchmark/Isaac-GR00T robocasa-benchmark/openpi; do
  d=$R/src/$(basename $repo)
  [ -d $d ] || git clone -q https://github.com/$repo.git $d
  echo "$repo $(git -C $d rev-parse HEAD)"
done
export HF_HOME=$R/hf
/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/venv/bin/python - <<PY
from huggingface_hub import snapshot_download
p = snapshot_download("robocasa/robocasa365_checkpoints", local_dir="$R/ckpt", allow_patterns=[
    "gr00t_n1-5/foundation_model_learning/pretraining/checkpoint-80000/*",
    "gr00t_n1-5/foundation_model_learning/target_posttraining/composite_seen/checkpoint-60000/*",
    "pi05_pretrain_human300/multitask_learning/75000/params/*",
    "pi05_pretrain_human300/multitask_learning/75000/assets/*",
    "pi05_pretrain_human300/multitask_learning/75000/_CHECKPOINT_METADATA",
    "README.md"], ignore_patterns=["*optimizer.pt", "*rng_state*", "*.mp4"])
print(p)
PY
du -sh $R/ckpt/* $R/src
echo DONE
