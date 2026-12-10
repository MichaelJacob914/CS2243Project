#!/bin/bash
#SBATCH --job-name=s3_data
#SBATCH --output=logs/slurm/%x_%j.out
#SBATCH --error=logs/slurm/%x_%j.out
#SBATCH --account=hankyang_lab
#SBATCH --partition=shared,sapphire
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
# Stage 3 data: robomimic Tool Hang PH low-dim demos -> DPPO train.npz + normalization.npz, and the env metadata
# robomimic needs to build the env (from the dataset's own env_args).
#   sbatch scripts/chain/s3_data.sbatch
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"; source scripts/chain/env.sh
RAW=$DATA_ROOT/robomimic_raw/tool_hang/ph
OUT=$DATA_ROOT/dppo_log/robomimic/tool_hang
H5=$RAW/low_dim_v141.hdf5
mkdir -p "$RAW" "$OUT" cfg/adsrl/env_meta
if [ ! -s "$H5" ]; then
  # curl without -R keeps today's date on the file (netscratch purges by age; the server copy is from 2022)
  curl -fL --retry 5 -o "$H5.part" http://downloads.cs.stanford.edu/downloads/rt_benchmark/tool_hang/ph/low_dim_v141.hdf5
  mv "$H5.part" "$H5"
fi
ls -l "$H5"

python - "$H5" cfg/adsrl/env_meta/tool_hang.json <<'PY'
import json, sys
import h5py
h5, out = sys.argv[1:]
with h5py.File(h5, "r") as f:
    demos = list(f["data"].keys())
    obs = f["data/demo_0/obs"]
    dims = {k: obs[k].shape[1] for k in ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")}
    meta = json.loads(f["data"].attrs["env_args"])
    print(f"{len(demos)} demos, obs dims {dims} (total {sum(dims.values())}), action dim {f['data/demo_0/actions'].shape[1]}")
assert sum(dims.values()) == 53, dims
# same flags as DPPO's env_meta files (dsrl/dppo/cfg/robomimic/env_meta/square.json): low-dim, no rendering, no early done
meta["env_kwargs"].update(has_renderer=False, has_offscreen_renderer=False, ignore_done=True, use_object_obs=True,
                          use_camera_obs=False, reward_shaping=False, camera_depths=False)
json.dump(meta, open(out, "w"))
print("env meta:", json.dumps(meta))
PY
ln -sfn "$PWD/cfg/adsrl/env_meta/tool_hang.json" dsrl/dppo/cfg/robomimic/env_meta/tool_hang.json

python dsrl/dppo/script/dataset/process_robomimic_dataset.py --load_path "$H5" --save_dir "$OUT" --normalize 2>&1 | grep -vE "^(Train - |obs m|action m)" | tail -20
ls -l "$OUT"
# netscratch purges by file age: everything placed here must carry today's date (one-time check at placement)
n_old=$(find "$RAW" "$OUT" -type f -mtime +7 | wc -l)
echo "files older than 7 days under the new data dirs: $n_old"
[ "$n_old" -eq 0 ] || { find "$RAW" "$OUT" -type f -mtime +7 -exec touch {} +; echo "re-dated $n_old files once at placement"; }
echo "S3_DATA_OK"
