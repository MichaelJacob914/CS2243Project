"""Stage 2 prediction (no RL): by which denoising step has the avoidance policy decided its route, and how long
can the exact path still be adjusted?

At states the base policy visits, each action chunk moves the end effector by a net sideways amount dx. Where the
policy is choosing between two routes, dx over fresh start noises falls into two groups ("branching" states).
For those states this script injects random noise at step k, keeping the start noise, and measures

    flip(k)   how often the injected noise moves the chunk to the other group (changes the route choice);
    fine(k)   how much the injected noise still moves dx inside the group the chunk was in, relative to the
              spread of the base policy inside a group.

flip(k) is what a "which gap" reward needs; fine(k) is what a "how centred" reward needs. The step where flip(k)
has fallen away while fine(k) is still large is where the two rewards should start to disagree about k.

    python scripts/chain/avoid_windows.py --set m1 --out_dir results/chain/s2_avoid/windows

CPU is enough (the policy is a small MLP). Writes windows_<set>.json and windows_<set>.png.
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import adsrl  # noqa: E402,F401
from adsrl.avoid_env import AvoidTaskEnv  # noqa: E402
from adsrl.sampler import num_ddim_steps, steered_ddim_sample  # noqa: E402
from avoid_calibrate import load  # noqa: E402


@torch.no_grad()
def visited_states(cfg, model, n_episodes, seed, device):
    """Normalized observations (and raw xy) at chunk boundaries of base-policy rollouts."""
    env = AvoidTaskEnv(cfg.normalization_path, task="goal")
    gen = torch.Generator().manual_seed(seed)
    H, A = cfg.act_steps, cfg.action_dim
    obs_all, xy_all = [], []
    for _ in range(n_episodes):
        obs = env.reset()
        xy = np.asarray(env.env.robot.current_c_pos[:2], np.float32)
        for _ in range(cfg.env.max_episode_steps // H):
            if env.failed or env.succeeded:
                break
            obs_all.append(obs.copy())
            xy_all.append(xy.copy())
            x_T = torch.randn(1, H, A, generator=gen).to(device)
            a = steered_ddim_sample(model, {"state": torch.as_tensor(obs, device=device)[None]}, x_T, 0, x_T)[0].cpu().numpy()
            for i in range(H):
                obs, _, _, info = env.step(a[i])
            xy = np.asarray(info["xy"], np.float32)
    return np.stack(obs_all), np.stack(xy_all), env


def two_means(v, iters=20):
    """1-d 2-means on (S, R): centres (S, 2) sorted, labels (S, R) in {0, 1}."""
    lo, hi = v.min(1, keepdim=True).values, v.max(1, keepdim=True).values
    c = torch.cat([lo, hi], 1)
    for _ in range(iters):
        lab = (v - c[:, :1]).abs() > (v - c[:, 1:]).abs()
        c0 = torch.where(~lab, v, torch.zeros_like(v)).sum(1) / (~lab).sum(1).clamp_min(1)
        c1 = torch.where(lab, v, torch.zeros_like(v)).sum(1) / lab.sum(1).clamp_min(1)
        c = torch.stack([c0, c1], 1)
    return c, lab


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--set", default="m1", choices=["m1", "m2", "m3"])
    p.add_argument("--n_episodes", type=int, default=30)
    p.add_argument("--n_ref", type=int, default=128, help="fresh start noises per state for the base cloud")
    p.add_argument("--n_x", type=int, default=8, help="start noises per state in the injection test")
    p.add_argument("--n_w", type=int, default=16, help="injected noises per (state, start noise, step)")
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0])
    p.add_argument("--min_sep", type=float, default=4.0, help="branching: group distance / within-group std")
    p.add_argument("--min_share", type=float, default=0.1, help="branching: share of the smaller group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out_dir", default=os.path.join(ROOT, "results", "chain", "s2_avoid", "windows"))
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    cfg, model = load(args.set, args.device)
    K = num_ddim_steps(model)
    H, A = cfg.act_steps, cfg.action_dim
    obs, xy, env = visited_states(cfg, model, args.n_episodes, args.seed, args.device)
    S = len(obs)
    a_scale = torch.as_tensor((env.action_max - env.action_min) / 2)  # normalized -> metres per step (up to an offset)
    gen = torch.Generator().manual_seed(args.seed + 1)
    s_all = torch.as_tensor(obs, device=args.device)

    def dx_of(a):  # (..., H, A) normalized chunk -> net sideways motion in metres, offset removed consistently
        return (a[..., 0] * a_scale[0]).sum(-1)

    # base cloud per state
    R = args.n_ref
    xT = torch.randn(S * R, H, A, generator=gen)
    base = steered_ddim_sample(model, {"state": s_all.repeat_interleave(R, 0)}, xT, 0, xT).view(S, R, H, A)
    dxb = dx_of(base)  # (S, R)
    c, lab = two_means(dxb)
    within = torch.sqrt(((dxb - torch.where(lab, c[:, 1:], c[:, :1])) ** 2).mean(1)).clamp_min(1e-6)
    sep = (c[:, 1] - c[:, 0]) / within
    share = torch.minimum(lab.float().mean(1), 1 - lab.float().mean(1))
    branching = (sep >= args.min_sep) & (share >= args.min_share)
    thr = c.mean(1)  # (S,) boundary between the two groups
    idx = torch.nonzero(branching).flatten()
    print(f"{S} visited states, {len(idx)} branching (sep >= {args.min_sep}, smaller group >= {args.min_share})", flush=True)

    out = {"set": args.set, "K": K, "n_states": S, "n_branching": int(len(idx)), "seconds": None,
           "branching_y_range": [float(xy[idx.numpy(), 1].min()), float(xy[idx.numpy(), 1].max())] if len(idx) else None,
           "chance_flip": float((2 * share[idx] * (1 - share[idx])).mean()) if len(idx) else None, "by_scale": {}}  # fmt: skip
    if len(idx):
        B = len(idx)
        s_b = s_all[idx].repeat_interleave(args.n_x, 0)  # (B*n_x, obs)
        xT_b = torch.randn(B * args.n_x, H, A, generator=gen)
        a_b = steered_ddim_sample(model, {"state": s_b}, xT_b, 0, xT_b)
        thr_b = thr[idx].repeat_interleave(args.n_x, 0)
        lab_b = dx_of(a_b) > thr_b  # route of the unsteered chunk
        within_b = within[idx].repeat_interleave(args.n_x, 0)
        s_w = s_b.repeat_interleave(args.n_w, 0)
        xT_w = xT_b.repeat_interleave(args.n_w, 0)
        u = torch.randn(B * args.n_x * args.n_w, H, A, generator=gen).clamp_(-1, 1)
        for cs in args.scales:
            flip, fine = [], []
            for k in range(K):
                a = steered_ddim_sample(model, {"state": s_w}, xT_w, k, cs * u)
                dx = dx_of(a).view(B * args.n_x, args.n_w)
                same = (dx > thr_b[:, None]) == lab_b[:, None]
                flip.append(float((~same).float().mean()))
                # spread of dx among the noises that kept the route, relative to the base spread inside a group
                n_same = same.sum(1).clamp_min(1)
                mean_same = torch.where(same, dx, torch.zeros_like(dx)).sum(1) / n_same
                var_same = torch.where(same, (dx - mean_same[:, None]) ** 2, torch.zeros_like(dx)).sum(1) / n_same
                ok = same.sum(1) >= 4
                fine.append(float((var_same[ok].sqrt() / within_b[ok]).mean()) if ok.any() else float("nan"))
            out["by_scale"][f"{cs:g}"] = {"flip": flip, "fine": fine}
            f = np.array(flip)
            last = int(np.max(np.nonzero(f >= 0.1 * f[0])[0])) if f[0] > 0 else 0
            out["by_scale"][f"{cs:g}"]["last_step_with_flip_ge_10pct_of_step0"] = last
            print(f"scale {cs:g}: flip by step {np.round(f, 3).tolist()}", flush=True)
            print(f"scale {cs:g}: fine by step {np.round(fine, 3).tolist()}", flush=True)
            print(f"scale {cs:g}: the route can still be changed up to about step {last}", flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(args.out_dir, f"windows_{args.set}.json"), "w"), indent=1)

    if len(idx):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for cs, ls in zip(out["by_scale"], ("-", "--", ":")):
            d = out["by_scale"][cs]
            ax[0].plot(range(K), d["flip"], "o" + ls, color="#1f4e79", ms=4, label=f"noise scale {cs}")
            ax[1].plot(range(K), d["fine"], "o" + ls, color="#c0392b", ms=4, label=f"noise scale {cs}")
        ax[0].axhline(out["chance_flip"], color="0.5", ls=":", lw=1)
        ax[0].set(xlabel="step k of the injection", ylabel="share of chunks moved to the other route",
                  title="route choice (what a 'which gap' reward needs)")
        ax[1].set(xlabel="step k of the injection", ylabel="sideways spread within the route / base spread",
                  title="fine position (what a 'how centred' reward needs)")
        for a_ in ax:
            a_.spines[["top", "right"]].set_visible(False)
            a_.legend(frameon=False, fontsize=8)
        fig.suptitle(f"policy {args.set.upper()}: {len(idx)} branching states of {S} visited, no RL")
        fig.tight_layout()
        fig.savefig(os.path.join(args.out_dir, f"windows_{args.set}.png"), dpi=150)
    print("AVOID_WINDOWS_DONE", json.dumps({k: v for k, v in out.items() if k != "by_scale"}), flush=True)


if __name__ == "__main__":
    main()
