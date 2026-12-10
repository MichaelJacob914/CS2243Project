"""Stage 3: pick the Tool Hang base checkpoint (no RL).

Evaluates every checkpoint of the pretraining run with the training-time eval protocol (AdsrlCallback.evaluate,
DDIM K from cfg/adsrl/tool_hang.yaml, x_T ~ N(0, I)) and picks the latest checkpoint whose success is within
--tol of --target (the weak-base regime of DICE-RL / OGPO, about 45%); if none is, the one closest to the target.
Points dppo/log/robomimic-pretrain/tool_hang/selected.pt (the base_policy_path of cfg/adsrl/tool_hang.yaml) at it.

    python scripts/chain/s3_select.py --pretrain_dir $(cat results/chain/s3_toolhang/pretrain_dir.txt)

Rows go to <out_dir>/select.csv (finished checkpoints are skipped on rerun); the choice to <out_dir>/selected.json.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pretrain_dir", required=True)
    p.add_argument("--target", type=float, default=0.45)
    p.add_argument("--tol", type=float, default=0.10)
    p.add_argument("--n_episodes", type=int, default=100)
    p.add_argument("--n_envs", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out_dir", default=os.path.join(ROOT, "results", "chain", "s3_toolhang"))
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    import hydra
    from base_eval import BaseAgent, load_cfg, train_adsrl
    from omegaconf import OmegaConf

    from adsrl.base_policy import SteeredBasePolicy
    from adsrl.env import XTAugmentWrapper
    from env_utils import ActionChunkWrapper, ObservationWrapperRobomimic, make_robomimic_env
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    ckpts = sorted(glob.glob(os.path.join(args.pretrain_dir, "checkpoint", "state_*.pt")),
                   key=lambda f: int(re.findall(r"state_(\d+)\.pt", f)[0]))
    assert ckpts, f"no checkpoints in {args.pretrain_dir}/checkpoint"
    logdir = os.path.join(args.out_dir, "select_logdir")
    os.makedirs(logdir, exist_ok=True)
    cfg = load_cfg("tool_hang", None, args.n_envs, args.n_episodes, logdir, args.seed)
    cfg.device = cfg.model.device = args.device

    def make_env():
        env = make_robomimic_env(
            env=cfg.env_name, normalization_path=cfg.normalization_path,
            low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path,
        )  # fmt: skip
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        return ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)

    eval_env = XTAugmentWrapper(make_vec_env(make_env, n_envs=args.n_envs, vec_env_cls=SubprocVecEnv), cfg.act_steps, cfg.action_dim)
    norm = np.load(cfg.normalization_path)
    out_csv = os.path.join(args.out_dir, "select.csv")
    done = {}
    if os.path.exists(out_csv):
        done = {r["ckpt"]: r for r in csv.DictReader(open(out_csv))}
    for f in ckpts:
        if f in done:
            continue
        torch.manual_seed(args.seed)
        mcfg = OmegaConf.to_container(cfg.model, resolve=True)
        mcfg["network_path"] = f
        base_model = hydra.utils.instantiate(OmegaConf.create(mcfg)).eval()
        steered = SteeredBasePolicy(base_model, cfg.obs_dim, cfg.act_steps, cfg.action_dim)
        eval_env.seed(args.seed + 1000)  # same initial states for every checkpoint
        cb = train_adsrl.AdsrlCallback(cfg, eval_env, steered, norm["obs_min"], norm["obs_max"], None)
        cb.model = BaseAgent(steered)
        t1 = time.time()
        res = cb.evaluate(deterministic=True, dump=False)
        s = float(res["success"])
        row = {"ckpt": f, "epoch": int(re.findall(r"state_(\d+)\.pt", f)[0]), "success": s,
               "se": float(np.sqrt(s * (1 - s) / args.n_episodes)), "n": args.n_episodes,
               "mean_ep_len_success": res["mean_ep_len_success"], "eval_s": round(time.time() - t1, 1)}  # fmt: skip
        new = not os.path.exists(out_csv)
        with open(out_csv, "a", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(row))
            if new:
                wr.writeheader()
            wr.writerow(row)
        done[f] = row
        print("S3_SELECT", json.dumps(row), flush=True)
        del base_model, steered
    eval_env.close()

    rows = sorted(({**r, "epoch": int(r["epoch"]), "success": float(r["success"])} for r in done.values()), key=lambda r: r["epoch"])
    near = [r for r in rows if abs(r["success"] - args.target) <= args.tol]
    pick = near[-1] if near else min(rows, key=lambda r: (abs(r["success"] - args.target), -r["epoch"]))
    link = os.path.join(os.path.dirname(os.path.normpath(args.pretrain_dir)), "selected.pt")
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(pick["ckpt"], link)
    sel = {"ckpt": pick["ckpt"], "epoch": pick["epoch"], "success": pick["success"], "link": link,
           "rule": f"latest checkpoint with |success - {args.target}| <= {args.tol}" if near else
                   f"none within {args.tol} of {args.target}: closest", "all": [(r["epoch"], r["success"]) for r in rows]}  # fmt: skip
    json.dump(sel, open(os.path.join(args.out_dir, "selected.json"), "w"), indent=1)
    print("S3_SELECTED", json.dumps({k: v for k, v in sel.items() if k != "all"}), flush=True)
    print("success by epoch:", " ".join(f"{e}:{s:.2f}" for e, s in sel["all"]), flush=True)


if __name__ == "__main__":
    main()
