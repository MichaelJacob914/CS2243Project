"""exp31: Aligned-energy Gradient Guidance on Robomimic (can, square, transport) using the trained
differentiable offline critics from exp28 (E = -mean_logit Q^pi(s, a)).

Compares base, one-step guidance (k=0, k=mid, k=K-1) vs. every-step guidance (all) at matched
total push (lam_single = K * lam_all) on identical noise streams across 100 episodes per condition.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import hydra
import numpy as np
import torch
import torch.nn as nn
from omegaconf import OmegaConf

OmegaConf.register_new_resolver("eval", eval, replace=True)

PROJ = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window"
SCRATCH = "/n/netscratch/qianqian_lab/Lab/mgjacob"
DSRL_DIR = os.path.join(PROJ, "dsrl")
for p in (PROJ, DSRL_DIR, os.path.join(DSRL_DIR, "dppo")):
    if p not in sys.path:
        sys.path.insert(0, p)

from adsrl.guidance import guided_ddim_sample  # noqa: E402
from adsrl.sampler import num_ddim_steps  # noqa: E402


class CriticEnsemble(nn.Module):
    def __init__(self, in_dim: int, members: int, hidden: int = 256, layers: int = 3):
        super().__init__()
        nets = []
        for _ in range(members):
            seq, d = [], in_dim
            for _ in range(layers):
                seq += [nn.Linear(d, hidden), nn.ReLU()]
                d = hidden
            seq.append(nn.Linear(d, 1))
            nets.append(nn.Sequential(*seq))
        self.members = nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([f(x).squeeze(-1) for f in self.members])


TASKS = {
    "can": (
        f"{SCRATCH}/dsrl-robot/log/robomimic-pretrain/can/can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/checkpoint/state_5000.pt",
        f"{SCRATCH}/dsrl-robot/log/robomimic/can/normalization.npz",
        f"{SCRATCH}/exp28/critics/can.pt",
    ),
    "square": (
        f"{SCRATCH}/dsrl-robot/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt",
        f"{SCRATCH}/dsrl-robot/log/robomimic/square/normalization.npz",
        f"{SCRATCH}/exp28/critics/square.pt",
    ),
    "transport": (
        f"{SCRATCH}/dsrl-robot/log/robomimic-pretrain/transport/transport_pre_diffusion_mlp_ta8_td100_ddim-100steps_size2048/2025-04-21_08-40-08_47/checkpoint/state_3000.pt",
        f"{SCRATCH}/dsrl-robot/log/robomimic/transport/normalization.npz",
        f"{SCRATCH}/exp28/critics/transport.pt",
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ckpt_path, norm_path, critic_path = TASKS[args.task]
    cfg = OmegaConf.load(os.path.join(PROJ, "cfg", "adsrl", f"{args.task}.yaml"))
    cfg.base_policy_path = ckpt_path
    cfg.normalization_path = norm_path
    cfg.dppo_path = os.path.join(DSRL_DIR, "dppo")
    cfg.device = "cuda:0"

    base_model = hydra.utils.instantiate(OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))).eval()
    for p in base_model.parameters():
        p.requires_grad_(False)
    K = num_ddim_steps(base_model)

    c_blob = torch.load(critic_path, map_location="cuda:0", weights_only=False)
    critic = CriticEnsemble(c_blob["in_dim"], c_blob["members"], c_blob["hidden"], c_blob["layers"]).to("cuda:0").eval()
    critic.load_state_dict(c_blob["state"])
    for p in critic.parameters():
        p.requires_grad_(False)
    print(f"[{args.task}] loaded K={K}, critic in_dim={c_blob['in_dim']} val_auc={c_blob['val_auc']:.3f}", flush=True)

    from env_utils import ActionChunkWrapper, ObservationWrapperRobomimic, make_robomimic_env
    env = make_robomimic_env(
        env=cfg.env_name, normalization_path=cfg.normalization_path,
        low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path,
    )
    env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
    env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)

    # Conditions: matched total push (lam_single = K * lam_all) at two strengths
    k_mid = K // 2
    k_last = K - 1
    conditions = [
        ("base", [False] * K, 0.0),
        # Moderate matched push (total push = 1.0)
        (f"k0_p1", [j == 0 for j in range(K)], float(K) * 1.0),
        (f"k{k_mid}_p1", [j == k_mid for j in range(K)], float(K) * 1.0),
        (f"k{k_last}_p1", [j == k_last for j in range(K)], float(K) * 1.0),
        ("all_p1", [True] * K, 1.0),
        # Stronger matched push (total push = 2.0)
        (f"k0_p2", [j == 0 for j in range(K)], float(K) * 2.0),
        (f"k{k_mid}_p2", [j == k_mid for j in range(K)], float(K) * 2.0),
        (f"k{k_last}_p2", [j == k_last for j in range(K)], float(K) * 2.0),
        ("all_p2", [True] * K, 2.0),
    ]

    csv_path = os.path.join(args.out, f"{args.task}_critic_guidance.csv")
    fields = ["task", "condition", "episodes", "success_rate", "mean_disp", "elapsed_s"]
    done_conds = set()
    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                done_conds.add(row["condition"])
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    H, A = cfg.act_steps, cfg.action_dim
    max_chunks = cfg.env.max_episode_steps // H

    for cname, mask_list, lam in conditions:
        if cname in done_conds:
            print(f"[{args.task}] {cname}: already done, skipping", flush=True)
            continue
        mask = np.asarray(mask_list, dtype=bool)
        t0 = time.time()
        succs, disps = [], []
        for ep in range(args.episodes):
            np.random.seed(1000 + ep)
            obs = env.reset()
            if isinstance(obs, tuple):
                obs = obs[0]
            done, ok, ch = False, False, 0
            ep_disp = []
            while not done and ch < max_chunks:
                obs_t = torch.from_numpy(np.asarray(obs, dtype=np.float32).reshape(1, -1)).to("cuda:0")
                rng = np.random.default_rng([42, ep, ch])
                x_T = torch.from_numpy(rng.standard_normal((1, H, A)).astype(np.float32)).to("cuda:0")

                def energy_fn(a_model):
                    feat = torch.cat([obs_t.expand(a_model.shape[0], -1), a_model.reshape(a_model.shape[0], -1)], dim=1)
                    return -critic(feat).mean(dim=0)

                a_g, a_u, _ = guided_ddim_sample(base_model, {"state": obs_t}, x_T, mask, lam, 1.0, energy_fn)
                ep_disp.append(float((a_g - a_u).norm().item()))
                out = env.step(a_g[0].cpu().numpy())
                obs, rew, done = out[0], float(out[1]), bool(out[2])
                if rew > -cfg.env.reward_offset:
                    ok = True
                ch += 1
            succs.append(int(ok))
            disps.append(float(np.mean(ep_disp)))
        sr = float(np.mean(succs))
        md = float(np.mean(disps))
        dt = time.time() - t0
        print(f"[{args.task}] {cname:10s} | success={sr*100:5.1f}% ({sum(succs)}/{args.episodes}) | disp={md:.3f} | {dt:.1f}s", flush=True)
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(dict(
                task=args.task, condition=cname, episodes=args.episodes,
                success_rate=round(sr, 4), mean_disp=round(md, 4), elapsed_s=round(dt, 1),
            ))
    env.close()
    print("DONE ->", csv_path, flush=True)


if __name__ == "__main__":
    main()
