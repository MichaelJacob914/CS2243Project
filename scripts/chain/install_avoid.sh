#!/bin/bash
# Stage 2 setup: the D3IL obstacle-avoidance environment (allenzren/d3il fork, as DPPO uses) and DPPO's pre-trained
# two-route diffusion policies M1/M2/M3 with their normalization files. Adds to the venv built by install_venv.sh.
# Safe to rerun. Layout under dsrl/dppo/log (-> $DATA_ROOT/dppo_log), mirroring DPPO's DPPO_LOG_DIR / DPPO_DATA_DIR:
#   d3il-pretrain/m<i>/avoid_d5<j>_r12_pre_diffusion_mlp_ta4_td20/<date>/checkpoint/state_<n>.pt
#   d3il/avoid_m<i>/{normalization.npz, train.npz}
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ADSRL_ROOT"
[ -d third_party/d3il ] || git clone --depth 1 https://github.com/allenzren/d3il third_party/d3il
# -c: keep every version of requirements-lock.txt (an unconstrained "pin" pulls numpy 2 and breaks the venv)
uv pip install pin gin-config -c "$DATA_ROOT/cache/$USER/requirements-lock.local.txt.pinned"
UV_CACHE_DIR=/tmp/uv-cache-$USER UV_LINK_MODE=copy uv pip install --no-deps \
    -e third_party/d3il/environments/d3il -e third_party/d3il/environments/d3il/envs/gym_avoiding_env
LOG=$DATA_ROOT/dppo_log
dl_file() {  # <drive file id> <destination path>
    [ -s "$2" ] && { echo "have $2"; return; }
    mkdir -p "$(dirname "$2")"; gdown "$1" -O "$2"
}
dl_dir() {   # <drive folder id> <destination dir>
    [ -s "$2/normalization.npz" ] && { echo "have $2"; return; }
    mkdir -p "$2"; gdown --folder "https://drive.google.com/drive/folders/$1" -O "$2"
}
P=$LOG/d3il-pretrain
dl_file 1JdEOG0KsCA9EX9zq09DE0xkTB4xy6DNp $P/m1/avoid_d56_r12_pre_diffusion_mlp_ta4_td20/2024-07-06_22-50-07/checkpoint/state_10000.pt
dl_file 1wAmRHzRZ4O5z_ZWDhVg5JFZbugo4cHKA $P/m2/avoid_d57_r12_pre_diffusion_mlp_ta4_td20/2024-07-07_13-12-09/checkpoint/state_15000.pt
dl_file 1w5X1lJZd0wI6E2XRdj839TqJ_9EziGRx $P/m3/avoid_d58_r12_pre_diffusion_mlp_ta4_td20/2024-07-07_13-54-54/checkpoint/state_15000.pt
dl_dir 1ZAPvLQwv2y4Q98UDVKXFT4fvGF5yhD_o $LOG/d3il/avoid_m1
dl_dir 1wyJi1Zbnd6JNy4WGszHBH40A0bbl-vkd $LOG/d3il/avoid_m2
dl_dir 1mNXCIPnCO_FDBlEj95InA9eWJM2XcEEj $LOG/d3il/avoid_m3
# one-time date fix for the files this script placed (see install_venv.sh)
today=$(date +%F)
for d in "$P" "$LOG/d3il"; do
    find "$d" ! -newermt "$today" -exec touch -h {} +
    echo "$d: old-dated left: $(find "$d" ! -newermt "$today" | wc -l)"
done
env -u MUJOCO_GL -u PYOPENGL_PLATFORM python -c "import gym, gym_avoiding, pinocchio, gin; print('avoid imports ok')"
find "$P" "$LOG/d3il" -type f | sed "s#$LOG/##"
echo INSTALL_AVOID_OK
