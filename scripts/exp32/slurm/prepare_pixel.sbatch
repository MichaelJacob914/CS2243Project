#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp32 pixel-space models: openai/guided-diffusion code (--no-deps, into PYLIB) and the two ADM ImageNet-256
# checkpoints (class-conditional; unconditional = the DPS benchmark's ImageNet prior) from openaipublic.
set -euo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
W=$E32/weights/adm
mkdir -p $W
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
for f in 256x256_diffusion.pt 256x256_diffusion_uncond.pt; do
  if [ ! -s $W/$f ]; then
    curl -fsSL --retry 3 -o $W/$f.part https://openaipublic.blob.core.windows.net/diffusion/jul-2021/$f
    mv $W/$f.part $W/$f
  fi
done
ls -l $W
echo DONE
