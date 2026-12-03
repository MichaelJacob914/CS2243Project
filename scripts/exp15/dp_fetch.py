"""Fetch Diffusion Policy (Chi et al. 2023) low-dim checkpoints and keep only what the window estimate needs.

For each task x {cnn, transformer}: download train_0/checkpoints/latest.ckpt (~1 GB, includes optimizer state),
save {cfg, ema (or raw) model state_dict} to <DPPO_LOG>/dp_zoo/<task>_<arch>.pt (tens of MB), delete the download.
Resumable: existing outputs are skipped. Network access needed.

    python scripts/exp15/dp_fetch.py
"""
import os
import subprocess
import sys

import dill
import torch
from omegaconf import OmegaConf

from paths import DP_ZOO as OUT
URL = "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/{t}/diffusion_policy_{a}/train_0/checkpoints/latest.ckpt"
TASKS = ["pusht", "block_pushing", "kitchen", "lift_ph", "lift_mh", "can_ph", "can_mh", "square_ph", "square_mh",
         "transport_ph", "transport_mh", "tool_hang_ph"]

os.makedirs(OUT, exist_ok=True)
for t in TASKS:
    for a in ("cnn", "transformer"):
        dst = f"{OUT}/{t}_{a}.pt"
        if os.path.exists(dst):
            continue
        tmp = f"{OUT}/{t}_{a}.ckpt.tmp"
        r = subprocess.run(["curl", "-s", "-f", "-o", tmp, URL.format(t=t, a=a)])
        if r.returncode:
            print("FAIL download", t, a, flush=True)
            continue
        p = torch.load(tmp, pickle_module=dill, map_location="cpu", weights_only=False)
        cfg = p["cfg"]
        sd = p["state_dicts"]["ema_model"] if cfg.training.use_ema else p["state_dicts"]["model"]
        torch.save({"cfg": OmegaConf.to_container(cfg, resolve=False), "state_dict": sd,
                    "ema": bool(cfg.training.use_ema), "url": URL.format(t=t, a=a)}, dst + ".tmp")
        os.replace(dst + ".tmp", dst)
        os.remove(tmp)
        print("ok", t, a, f"{os.path.getsize(dst) / 1e6:.0f} MB", cfg.policy._target_, flush=True)
sys.exit(0)
