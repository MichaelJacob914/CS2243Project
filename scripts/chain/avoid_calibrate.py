"""Stage 2 calibration (no RL): what does the frozen avoidance policy do, and how hard is each reward?

Rolls out the base policy (fresh x_T every chunk, deterministic DDIM) and records per episode which gap of the
last row it took, where it crossed that row, whether it collided and whether it reached the goal line. From this
it reports the success of every task in adsrl/avoid_env.py and the gate tolerance that gives a chosen base success.

    python scripts/chain/avoid_calibrate.py --set m1 --n_episodes 200 --out_dir results/chain/s2_avoid/calib

Single process, CPU is enough. Writes <out_dir>/calib_<set>.json and calib_<set>.npz (per-episode records and
the xy trajectories), and calib_<set>.png (trajectories coloured by gap).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import adsrl  # noqa: E402,F401  (puts dsrl/dppo on sys.path)
from adsrl.avoid_env import GOAL_Y, L3_GAP_CENTERS, AvoidTaskEnv  # noqa: E402
from adsrl.model_utils import DSRL_DIR, abs_dsrl_path  # noqa: E402
from adsrl.sampler import steered_ddim_sample  # noqa: E402


def load(set_name, device):
    import hydra
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    cfg = OmegaConf.load(os.path.join(ROOT, "cfg", "adsrl", f"avoid_{set_name}.yaml"))
    cfg.base_policy_path = abs_dsrl_path(cfg.base_policy_path)
    cfg.normalization_path = abs_dsrl_path(cfg.normalization_path)
    cfg.device = device
    cfg.log_dir = os.path.join(ROOT, "logs")
    model = hydra.utils.instantiate(OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))).eval()
    return cfg, model


@torch.no_grad()
def rollout(cfg, model, n_episodes, seed, device):
    env = AvoidTaskEnv(cfg.normalization_path, task="goal")
    gen = torch.Generator().manual_seed(seed)
    H, A = cfg.act_steps, cfg.action_dim
    chunks = cfg.env.max_episode_steps // H
    rec = {k: [] for k in ("gap", "gate_x", "gate_err", "failed", "goal", "final_x")}
    trajs = np.full((n_episodes, chunks * H + 1, 2), np.nan, np.float32)
    for ep in range(n_episodes):
        obs = env.reset()
        trajs[ep, 0] = env.env.robot.current_c_pos[:2]
        info, t = None, 0
        for _ in range(chunks):
            x_T = torch.randn(1, H, A, generator=gen).to(device)
            a = steered_ddim_sample(model, {"state": torch.as_tensor(obs, device=device)[None]}, x_T, 0, x_T)[0].cpu().numpy()
            for i in range(H):
                obs, _, _, info = env.step(a[i])
                t += 1
                trajs[ep, t] = info["xy"]
        rec["gap"].append(info["gap"])
        rec["gate_x"].append(info["gate_x"])
        rec["gate_err"].append(info["gate_err"])
        rec["failed"].append(info["failed"])
        rec["goal"].append(env.succeeded)
        rec["final_x"].append(info["xy"][0])
    return {k: np.asarray(v) for k, v in rec.items()}, trajs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="m1", choices=["m1", "m2", "m3"])
    p.add_argument("--n_episodes", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--gate_target", type=float, default=0.3, help="base success the gate tolerance should give")
    p.add_argument("--out_dir", default=os.path.join(ROOT, "results", "chain", "s2_avoid", "calib"))
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    cfg, model = load(args.set, args.device)
    rec, trajs = rollout(cfg, model, args.n_episodes, args.seed, args.device)
    n = args.n_episodes
    goal = rec["goal"]
    out = {"set": args.set, "n_episodes": n, "seconds": round(time.time() - t0, 1),
           "goal": float(goal.mean()), "failed": float(rec["failed"].mean()),
           "gap_share": {str(g): float((rec["gap"] == g).mean()) for g in (-1, 5, 6, 7, 8)},
           "route_success": {f"route{g}": float((goal & (rec["gap"] == g)).mean()) for g in (5, 6, 7, 8)},
           "gate_err_quantiles_among_goal": {}, "gate_success_by_tol": {}}  # fmt: skip
    err = rec["gate_err"][goal]
    if err.size:
        out["gate_err_quantiles_among_goal"] = {str(q): float(np.quantile(err, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)}
        for tol in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06):
            out["gate_success_by_tol"][str(tol)] = float((goal & (rec["gate_err"] <= tol)).mean())
        # tolerance that gives the target base success: the matching quantile of the error over all episodes
        e_all = np.where(goal, rec["gate_err"], np.inf)
        out["gate_tol_for_target"] = float(np.sort(e_all)[max(int(round(args.gate_target * n)) - 1, 0)])
        out["gate_x_mean_by_gap"] = {str(g): float(rec["gate_x"][rec["gap"] == g].mean()) for g in (5, 6, 7, 8) if (rec["gap"] == g).any()}
    json.dump(out, open(os.path.join(args.out_dir, f"calib_{args.set}.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(args.out_dir, f"calib_{args.set}.npz"), trajs=trajs, **rec)
    print("AVOID_CALIB", json.dumps(out), flush=True)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {5: "#1f77b4", 6: "#ff7f0e", 7: "#2ca02c", 8: "#9467bd", -1: "0.6"}
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    for ep in range(min(n, 150)):
        g = int(rec["gap"][ep])
        ax.plot(trajs[ep, :, 0], trajs[ep, :, 1], color=colors[g], lw=0.6, alpha=0.5, ls=":" if rec["failed"][ep] else "-")
    for x in (0.35, 0.5, 0.65):
        ax.plot(x, 0.26, "ks", ms=7)
    for x in (0.425, 0.575):
        ax.plot(x, 0.08, "ks", ms=7)
    ax.plot(0.5, -0.1, "ks", ms=7)
    ax.axhline(GOAL_Y, color="0.3", ls="--", lw=1)
    for g, c in L3_GAP_CENTERS.items():
        ax.plot(c, 0.26, "|", color=colors[g], ms=14, mew=2)
    ax.set(xlabel="x (m)", ylabel="y (m)", title=f"base policy {args.set.upper()}: {n} episodes, colour = gap taken (dotted = failed)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"calib_{args.set}.png"), dpi=150)


if __name__ == "__main__":
    main()
