#!/bin/bash
#SBATCH --output=logs/slurm/%x_%j.out
# Restore the DPPO / DSRL assets that netscratch's 90-day purge removed on 2026-12-03 (gdown keeps Google Drive's
# 2024 mtimes, so freshly downloaded files looked old). Only files missing or empty in $EXP15_DPPO_LOG are fetched:
#   1) DSRL's base-policy folder (robomimic-pretrain/..., the install.sbatch source), staged, missing files moved in;
#   2) DPPO's robomimic MH state datasets (train.npz + normalization.npz) for lift / can / square / transport;
#   3) scripts/exp15/download_dppo_assets.sh (D3IL Avoid m1-m3, kitchen, furniture, gym data, the DPPO zoo).
# Every file this job created (ctime after the start marker) gets its mtime set to now, so it carries its real
# arrival time on scratch. Then: non-empty + load check of every policy our studies use, and an inventory (no
# changes) of files still dated before 2026-09-05, i.e. at risk of the next purge.
# Exit status: non-zero iff a REQUIRED asset (robomimic policies + normalization/train, td20) is missing
# or fails to load; other download failures are listed in the log only. Run from the adsrl_window repo root.
source scripts/exp15/slurm/env.sh
L=$EXP15_DPPO_LOG
G=$SCRATCH/dsrl-robot/venv/bin/gdown
W=$SCRATCH/restore-20261204
mkdir -p $W
MARK=$W/start.marker
touch $MARK

move_missing() {  # move files of staged root $1 into $L where the target is missing or empty
  local root=$1
  (cd $root && find . -type f) | while read -r rel; do
    rel=${rel#./}
    if [ ! -s "$L/$rel" ]; then mkdir -p "$(dirname "$L/$rel")"; mv "$root/$rel" "$L/$rel"; echo "restored $rel"; fi
  done
}

echo "== 1) DSRL base-policy folder"
$G --folder https://drive.google.com/drive/folders/1kzC49RRFOE7aTnJh_7OvJ1K5XaDmtuh1 -O $W/dsrl --remaining-ok -q \
  || echo "FAIL dsrl folder"
root=$(dirname "$(find $W/dsrl -maxdepth 3 -type d -name robomimic-pretrain | head -1)")
[ -d "$root" ] && move_missing "$root"

echo "== 2) DPPO robomimic MH state datasets"
declare -A DS=([lift]=1lbXgMKBTAiFdJqPZqWXpwjEyrVW16MBu [can]=1J1qSvsDEf40jnMZY9W0r6ww--E3MdmK3
               [square]=1mVVNOJ6wt2EXoapF7PKkcqxbsB9gvK-B [transport]=1EVHmFx-YdX4MEE1EjwduVayvaH9vvqvK)
for t in lift can square transport; do
  [ -s $L/robomimic/$t/train.npz ] && [ -s $L/robomimic/$t/normalization.npz ] && continue
  $G --folder https://drive.google.com/drive/folders/${DS[$t]} -O $W/data_$t -q || echo "FAIL data $t"
  d=$(dirname "$(find $W/data_$t -name train.npz | head -1)")
  for f in train.npz normalization.npz; do
    if [ -s "$d/$f" ] && [ ! -s $L/robomimic/$t/$f ]; then mkdir -p $L/robomimic/$t; mv "$d/$f" $L/robomimic/$t/$f; echo "restored robomimic/$t/$f"; fi
  done
done

echo "== 3) DPPO assets (Avoid, kitchen, furniture, gym, zoo)"
GDOWN=$G EXP15_DPPO_LOG=$L bash scripts/exp15/download_dppo_assets.sh

echo "== mtime = arrival time for every file this job created"
n=0
while read -r f; do touch -m "$f"; n=$((n + 1)); done < <(find $L -type f -cnewer $MARK)
echo "touched $n files"
rm -rf $W/dsrl $W/data_*  # this job's own staging copies (files already present in $L)

echo "== verify required assets"
$PY - <<'EOF'
import os, sys
import numpy as np
sys.path.insert(0, "scripts/exp15")
from tasks import CKPT, load_policy
L = os.environ["EXP15_DPPO_LOG"]
bad = []
for t in ["lift", "can", "square", "transport", "td20", "avoid_m1", "avoid_m2", "avoid_m3"]:
    try:
        name = "transport_pre_diffusion_mlp_ta8_td20@8000" if t == "td20" else t
        load_policy(name, 8, "cpu")
        print("load ok", t, flush=True)
    except Exception as e:  # report every failing policy, then fail the job below
        bad += [t] if not t.startswith("avoid") else []  # Avoid runs use the D3IL venv: reported, not required
        print("LOAD FAIL", t, repr(e), flush=True)
for t in ["lift", "can", "square", "transport"]:
    for f in ["normalization.npz", "train.npz"]:
        p = f"{L}/robomimic/{t}/{f}"
        ok = os.path.getsize(p) > 0 if os.path.exists(p) else False
        print("data", "ok" if ok else "MISSING", p, flush=True)
        if ok:
            np.load(p)
        else:
            bad.append(p)
sys.exit(1 if bad else 0)
EOF
status=$?

echo "== at-risk inventory: files dated before 2026-09-05 (unchanged)"
for top in $L/*; do
  find $top -type f ! -newermt 2026-09-05 -printf "%s\n" | awk -v d=$(basename $top) \
    '{n++; s+=$1} END {if (n) printf "%-22s %6d files %8.1f MB\n", d, n, s/1e6}'
done
echo "== still missing or empty after restore (cheap check of the known asset lists)"
find $L -type f -size 0 | head -50
exit $status
