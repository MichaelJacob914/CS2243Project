#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# exp36 setup (CPU only): clone LIBERO-Plus (github.com/sylvestf/LIBERO-plus) and unpack its assets.zip
# (HF dataset Sylvest/LIBERO-plus) into the clone's libero/libero/, under $PI05/LIBERO-plus. Nothing is installed into
# an existing venv: like LIBERO-PRO (adsrl_pi0/env_pro.py), workers import the clone's `libero` package from its path
# with their own config dir ($PI05/.liberoplus). Idempotent: a finished step is skipped.
set -euo pipefail
PI05=/n/netscratch/qianqian_lab/Lab/mgjacob/pi05
PY=/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa/venv-gr00t/bin/python   # has huggingface_hub
D=$PI05/LIBERO-plus
cd $PI05
[ -d $D/.git ] || git clone https://github.com/sylvestf/LIBERO-plus.git $D
git -C $D rev-parse HEAD
mkdir -p $PI05/liberoplus_dl
if [ ! -d $D/libero/libero/assets/scenes ]; then
  $PY - <<'PYEOF'
from huggingface_hub import hf_hub_download, list_repo_files
files = list_repo_files("Sylvest/LIBERO-plus", repo_type="dataset")
print("repo files:", files)
p = hf_hub_download("Sylvest/LIBERO-plus", "assets.zip", repo_type="dataset",
                    local_dir="/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/liberoplus_dl")
print("downloaded", p)
PYEOF
  ls -la $PI05/liberoplus_dl
  unzip -q -o $PI05/liberoplus_dl/assets.zip -d $D/libero/libero/
fi
ls $D/libero/libero/assets | head -20
du -sh $D/libero/libero/assets
ls $D/libero/libero/benchmark | head; ls $D/libero/libero/bddl_files | head
cat $D/extra_requirements.txt || true
grep -n "libero_config_path\|LIBERO_CONFIG_PATH" -r $D/libero/libero/__init__.py | head
echo SETUP_OK
