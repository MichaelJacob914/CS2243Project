#!/bin/bash
# Download the DPPO assets the window study uses into $EXP15_DPPO_LOG (DPPO's log layout). Network only, resumable
# (existing files are skipped). Google Drive rate-limits: rerun after ~20 min if files are reported missing.
#   1) checkpoints + datasets (states only) of the DPPO-config tasks (Avoid, kitchen, furniture low, gym locomotion);
#   2) every non-image DPPO pretrained diffusion checkpoint (zoo_urls.txt) into zoo/, plus the furniture med datasets.
# robomimic lift/can/square/transport come with the DSRL setup (README). Diffusion Policy checkpoints: dp_fetch.py.
#   bash scripts/exp15/download_dppo_assets.sh        (from the repo root; needs gdown)
L=${EXP15_DPPO_LOG:-/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/log}
G=${GDOWN:-gdown}
ck() { mkdir -p "$L/$(dirname $1)"; [ -s "$L/$1" ] || $G --fuzzy -q "$2" -O "$L/$1" || echo "FAIL ckpt $1"; }
ds() { mkdir -p "$L/$1"; [ -s "$L/$1/train.npz" ] || $G --folder -q "$2" -O "$L/$1" || echo "FAIL data $1"; }

ck d3il-pretrain/m1/avoid_d56_r12_pre_diffusion_mlp_ta4_td20/2024-07-06_22-50-07/checkpoint/state_10000.pt https://drive.google.com/file/d/1JdEOG0KsCA9EX9zq09DE0xkTB4xy6DNp/view
ck d3il-pretrain/m2/avoid_d57_r12_pre_diffusion_mlp_ta4_td20/2024-07-07_13-12-09/checkpoint/state_15000.pt https://drive.google.com/file/d/1wAmRHzRZ4O5z_ZWDhVg5JFZbugo4cHKA/view
ck d3il-pretrain/m3/avoid_d58_r12_pre_diffusion_mlp_ta4_td20/2024-07-07_13-54-54/checkpoint/state_15000.pt https://drive.google.com/file/d/1w5X1lJZd0wI6E2XRdj839TqJ_9EziGRx/view
ck gym-pretrain/kitchen-complete-v0_pre_diffusion_mlp_ta4_td20/2024-10-20_16-47-42_42/checkpoint/state_8000.pt https://drive.google.com/file/d/1YBwyNd30a4_inu2sZzNSNLJQsj8fN3ZX/view
ck gym-pretrain/kitchen-partial-v0_pre_diffusion_mlp_ta4_td20/2024-10-20_16-48-29_42/checkpoint/state_8000.pt https://drive.google.com/file/d/1oSupKkUjCFQVWBIJV5Seh-CclWhgpopS/view
ck gym-pretrain/kitchen-mixed-v0_pre_diffusion_mlp_ta4_td20/2024-10-20_16-48-28_42/checkpoint/state_8000.pt https://drive.google.com/file/d/1X24Hqbn4b4xyLK_1A3D6zhSgsN7frVCG/view
ck furniture-pretrain/one_leg/one_leg_low_dim_pre_diffusion_mlp_ta8_td100/2024-07-22_20-01-16/checkpoint/state_8000.pt https://drive.google.com/file/d/1tP0i53EMwNyw_bS2lt9WtQDIAoTxn40g/view
ck furniture-pretrain/lamp/lamp_low_dim_pre_diffusion_mlp_ta8_td100/2024-07-23_01-28-20/checkpoint/state_8000.pt https://drive.google.com/file/d/1md5m4vpe5MmStu-fOk8snF-52BYGZpSc/view
ck furniture-pretrain/round_table/round_table_low_dim_pre_diffusion_mlp_ta8_td100/2024-07-23_01-28-26/checkpoint/state_8000.pt https://drive.google.com/file/d/1iJyqJr84AtszGqPeSysN70A-SmP73mKu/view
ds d3il/avoid_m1 https://drive.google.com/drive/folders/1ZAPvLQwv2y4Q98UDVKXFT4fvGF5yhD_o
ds d3il/avoid_m2 https://drive.google.com/drive/folders/1wyJi1Zbnd6JNy4WGszHBH40A0bbl-vkd
ds d3il/avoid_m3 https://drive.google.com/drive/folders/1mNXCIPnCO_FDBlEj95InA9eWJM2XcEEj
ds gym/kitchen-complete-v0 https://drive.google.com/drive/folders/18aqg7KIv-YNXohTsRR7Zmg-RyDtdhkLc
ds gym/kitchen-partial-v0 https://drive.google.com/drive/folders/1zLOx1q4FbJK1ZWLui_vhM2x1fMEkBC2D
ds gym/kitchen-mixed-v0 https://drive.google.com/drive/folders/1HRMM16UC10A00oBqjYOL1E8hS5icwtvo
ds gym/hopper-medium-v2 https://drive.google.com/drive/folders/18Ti-92XVq3sE24K096WAxjC_SCCngeHd
ds gym/walker2d-medium-v2 https://drive.google.com/drive/folders/1BJu8NklriunDHsDrLT6fEpcro3_2IPFf
ds gym/halfcheetah-medium-v2 https://drive.google.com/drive/folders/1Drel26tiuQ9oD3YNf1eyy0UVaf5SQj-U
ds furniture/one_leg_low https://drive.google.com/drive/folders/1v4LG2D1fS8id5hqE7Jjt7MYNFUEBNyh4
ds furniture/lamp_low https://drive.google.com/drive/folders/14MqDUmuNmTFcBtKw5gcvx7nuir0zmF7V
ds furniture/round_table_low https://drive.google.com/drive/folders/15oF3qiqGzlT_98FDoTIVtGmLtHd5SIbi
ds furniture/one_leg_med https://drive.google.com/drive/folders/1ohDuMSgCqGN1CSh1cI_8A0ia3DVHzj3w
ds furniture/lamp_med https://drive.google.com/drive/folders/1bhOoN0xet4ga0rOIvcRHUFoaCjPRNRLf
ds furniture/round_table_med https://drive.google.com/drive/folders/1U27xjdRrKlLC8E33o7jMFZ1HF5P_Soik

while read rel url; do  # zoo; a checkpoint already downloaded under another path is linked, not fetched twice
  f=$L/zoo/$rel; mkdir -p $(dirname $f); [ -s $f ] && continue
  old=$(find $L -path "$L/zoo" -prune -o -path "*$rel" -print -quit)
  if [ -n "$old" ]; then ln -s $old $f; else $G --fuzzy -q "$url" -O $f || echo "FAIL $rel"; fi
done < scripts/exp15/zoo_urls.txt
du -shL $L/*; echo done
