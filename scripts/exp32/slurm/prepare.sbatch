#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp32 setup: install the extra packages into PYLIB (--no-deps), then download weights / prompts / ImageNet subset.
set -euo pipefail
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/env.sh
mkdir -p $E32/pylib $HF_HOME
$PY -m pip install --no-deps --target $E32/pylib open_clip_torch==2.32.0 lpips==0.1.4 image-reward==1.5 \
  ftfy==6.3.1 wcwidth==0.2.13 fairscale==0.4.13 pyarrow==19.0.1
source /n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp32/slurm/ensure_deps.sh
$PY scripts/exp32/prepare.py --out $E32
echo DONE
