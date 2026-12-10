#!/bin/bash
# Submit stage 3 as one chain: data (CPU) -> pretrain (GPU) -> checkpoint selection + probe (GPU)
# -> one 4-arm pack per seed (GPU, ~1-1.5 days) -> summary (CPU). Each step waits for the previous one to succeed.
#   bash scripts/chain/s3_launch.sh                 # seed 1
#   SEEDS="1 2 3" bash scripts/chain/s3_launch.sh
#   FROM=sweep SEEDS="2 3" bash scripts/chain/s3_launch.sh    # more seeds once selected.pt exists
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
SEEDS=${SEEDS:-1}; FROM=${FROM:-data}
dep=""
if [ "$FROM" = data ]; then
  d=$(sbatch --parsable scripts/chain/s3_data.sbatch); echo "data: $d"
  p=$(sbatch --parsable --dependency=afterok:$d scripts/chain/s3_pretrain.sbatch); echo "pretrain: $p"
  s=$(sbatch --parsable --dependency=afterok:$p scripts/chain/s3_select.sbatch); echo "select + probe: $s"
  dep="--dependency=afterok:$s"
fi
ids=()
for seed in $SEEDS; do
  id=$(sbatch --parsable $dep --job-name=s3_th_s$seed scripts/chain/s3_sweep.sbatch "$seed"); echo "pack seed $seed: $id"; ids+=("$id")
done
all=$(IFS=:; echo "${ids[*]}")
sid=$(sbatch --parsable --dependency=afterany:$all --job-name=s3_summary --account=hankyang_lab --partition=shared,sapphire \
  -c 2 --mem=4G -t 00:15:00 --output=logs/slurm/%x_%j.out \
  --wrap "cd $PWD && source scripts/chain/env.sh && env -u MUJOCO_GL -u PYOPENGL_PLATFORM python scripts/chain/summarize_toolhang.py")
echo "summary: $sid"
echo "${d:-}:${p:-}:${s:-}:$all:$sid" > logs/chain_s3.jobids
