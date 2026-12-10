"""Per-step steering probe on robomimic (no RL): from a random start noise, how much of the base policy's own
repertoire can the agent's noise box still reach when it is injected at step k, and can it still switch modes?

At states the base policy visits in its own rollouts, for each step k and noise scale c (w = c * clip(N(0,1), -1, 1),
the box the agent's tanh output lives in), with n_x start noises x_T per state and n_w injections per x_T:

    cover(k)  share of the base policy's chunks at that state (n_ref fresh start noises) that some steered chunk
              from the same x_T lands near (within the 95th percentile of base-to-base nearest-neighbour distances),
              divided by the same share for n_w fresh unsteered chunks. 1 = the box reaches the whole repertoire.
    trap(k)   share of (state, x_T) pairs with cover < 0.5: the agent can reach less than half of what the policy does.
    out(k)    share of steered chunks further from every base chunk than that distance (off the repertoire).
    flip(k)   at states whose base chunks fall into two clearly separated groups (along the 2-means split): how often
              the injection moves the chunk to the other group (what a choice between modes needs).
    fine(k)   at those states: spread inside the group along the split, relative to the base spread inside a group.

Plus k = 0 with the noise rescaled to the length of a normal start noise ("sphere", the stage 3 control).
For transport and square the per-k numbers are compared with Charles's per-k RL results (seed 1; see RL_REF).

    python scripts/chain/rm_windows.py --task transport
    python scripts/chain/rm_windows.py --task tool_hang --network_path <checkpoint>

Needs a GPU node (robosuite uses EGL). Writes windows_<task>.json and windows_<task>.png in --out_dir.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from adsrl.model_utils import build_model  # noqa: E402
from adsrl.sampler import num_ddim_steps, steered_ddim_sample  # noqa: E402

# Charles's fixed-k RL results, det success, seed 1 (exp_3_wave1_square_transport, exp_5_transport_6M).
RL_REF = {
    "transport": {
        "3M": {0: 0.387, 3: 0.487, 5: 0.440, 8: 0.203, 11: 0.250, 14: 0.198, 16: 0.217, 19: 0.150},
        "4.79M": {0: 0.77, 3: 0.75, 5: 0.77, 8: 0.67, 11: 0.59, 14: 0.32, 16: 0.42, 19: 0.17},
    },
    "square": {"2M": {0: 0.948, 1: 0.965, 2: 0.945, 3: 0.958, 4: 0.960, 5: 0.953, 6: 0.925, 7: 0.812}},
}


@torch.no_grad()
def decode(model, s, x_T, k, w, per_call=8192):
    out = []
    for i in range(0, len(s), per_call):
        sl = slice(i, i + per_call)
        out.append(steered_ddim_sample(model, {"state": s[sl]}, x_T[sl], k, w[sl]))
    return torch.cat(out)


def two_means(x, iters=25):
    """x (S, R, D) -> unit split direction (S, D), projections (S, R), labels (S, R), centres along it (S, 2)."""
    S, R, D = x.shape
    mu = x.mean(1, keepdim=True)
    # start from the top principal direction of each state's cloud
    _, _, V = torch.linalg.svd(x - mu, full_matrices=False)
    p = ((x - mu) * V[:, :1, :]).sum(-1)
    lab = p > 0
    for _ in range(iters):
        n1 = lab.sum(1, keepdim=True).clamp_min(1)
        n0 = (~lab).sum(1, keepdim=True).clamp_min(1)
        c1 = (x * lab[..., None]).sum(1) / n1
        c0 = (x * (~lab)[..., None]).sum(1) / n0
        lab = (x - c1[:, None]).norm(dim=-1) < (x - c0[:, None]).norm(dim=-1)
    d = c1 - c0
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    proj = (x * d[:, None]).sum(-1)
    m1 = (proj * lab).sum(1) / lab.sum(1).clamp_min(1)
    m0 = (proj * ~lab).sum(1) / (~lab).sum(1).clamp_min(1)
    return d, proj, lab, torch.stack([m0, m1], 1)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["can", "square", "transport", "tool_hang"])
    p.add_argument("--network_path", default=None, help="checkpoint (default: the config's base_policy_path)")
    p.add_argument("--n_episodes", type=int, default=30, help="base-policy rollouts that supply the visited states")
    p.add_argument("--n_states", type=int, default=300)
    p.add_argument("--n_ref", type=int, default=128, help="fresh unsteered chunks per state (the repertoire)")
    p.add_argument("--n_x", type=int, default=4, help="start noises per state")
    p.add_argument("--n_w", type=int, default=64, help="injected noises per (state, start noise, step)")
    p.add_argument("--scales", type=float, nargs="+", default=[1.0, 2.0])
    p.add_argument("--min_sep", type=float, default=4.0, help="two groups: centre distance / within-group std")
    p.add_argument("--min_share", type=float, default=0.1, help="two groups: share of the smaller group")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out_dir", default=os.path.join(ROOT, "results", "chain", "probe"))
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    from authority import rollout_states

    cfg = OmegaConf.load(os.path.join(ROOT, "cfg", "adsrl", f"{args.task}.yaml"))
    model = build_model(cfg, device=args.device, network_path=args.network_path)
    K = num_ddim_steps(model)
    H, A = model.horizon_steps, model.action_dim
    D = H * A
    states = rollout_states(cfg, model, args.n_states, rng, args.device, n_episodes=args.n_episodes)
    S = len(states)
    print(f"{args.task}: K={K}, H={H}, A={A}, {S} visited states from {args.n_episodes} base rollouts", flush=True)
    gen = torch.Generator().manual_seed(args.seed + 1)
    dev = args.device
    s_all = torch.as_tensor(states, device=dev)

    # repertoire: n_ref fresh unsteered chunks per state
    R = args.n_ref
    xT = torch.randn(S * R, H, A, generator=gen).to(dev)
    base = decode(model, s_all.repeat_interleave(R, 0), xT, 0, xT).view(S, R, D)
    d_rr = torch.cdist(base, base)
    d_rr.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    q95 = d_rr.min(-1).values.quantile(0.95, dim=1)  # (S,)

    # mode structure
    dirn, proj, lab, cen = two_means(base)
    within = torch.sqrt(((proj - torch.where(lab, cen[:, 1:], cen[:, :1])) ** 2).mean(1)).clamp_min(1e-6)
    sep = (cen[:, 1] - cen[:, 0]).abs() / within
    share = torch.minimum(lab.float().mean(1), 1 - lab.float().mean(1))
    branching = (sep >= args.min_sep) & (share >= args.min_share)
    thr = cen.mean(1)
    print(f"{int(branching.sum())} of {S} states have two separated groups of chunks", flush=True)

    X, W = args.n_x, args.n_w
    SX = S * X
    s_x = s_all.repeat_interleave(X, 0)  # (SX, obs)
    xT_x = torch.randn(SX, H, A, generator=gen).to(dev)
    a0 = decode(model, s_x, xT_x, 0, xT_x)  # unsteered chunk per (state, x_T)
    base_x = base.repeat_interleave(X, 0)  # (SX, R, D)
    q95_x = q95.repeat_interleave(X, 0)
    s_w = s_x.repeat_interleave(W, 0)
    xT_w = xT_x.repeat_interleave(W, 0)

    def cover_of(chunks):  # chunks (SX, W, D) -> per (state, x_T) cover share (SX,)
        dmin = torch.cdist(base_x, chunks).min(-1).values  # (SX, R): each base chunk to its nearest steered chunk
        return (dmin <= q95_x[:, None]).float().mean(1)

    def out_of(chunks):
        dmin = torch.cdist(chunks, base_x).min(-1).values  # (SX, W)
        return float((dmin > q95_x[:, None]).float().mean())

    # reference: n_w fresh unsteered chunks per (state, x_T slot)
    xT_ref = torch.randn(SX * W, H, A, generator=gen).to(dev)
    ref = decode(model, s_w, xT_ref, 0, xT_ref).view(SX, W, D)
    cover_ref = cover_of(ref)
    cref = float(cover_ref.mean())
    print(f"reference cover of {W} fresh unsteered chunks: {cref:.3f}", flush=True)

    br_x = branching.repeat_interleave(X, 0)
    lab0 = (a0.view(SX, D) * dirn.repeat_interleave(X, 0)).sum(-1) > thr.repeat_interleave(X, 0)
    u = torch.randn(SX * W, H, A, generator=gen).clamp_(-1, 1).to(dev)

    def measure(a):
        a = a.view(SX, W, D)
        cov = cover_of(a) / max(cref, 1e-6)
        row = {"cover": float(cov.mean()), "trap": float((cov < 0.5).float().mean()), "out": out_of(a),
               "shift": float((a - a0.view(SX, 1, D)).norm(dim=-1).mean())}
        if br_x.any():
            pr = (a[br_x] * dirn.repeat_interleave(X, 0)[br_x][:, None]).sum(-1)  # (B, W)
            same = (pr > thr.repeat_interleave(X, 0)[br_x][:, None]) == lab0[br_x][:, None]
            row["flip"] = float((~same).float().mean())
            n_same = same.sum(1).clamp_min(1)
            m = torch.where(same, pr, torch.zeros_like(pr)).sum(1) / n_same
            v = torch.where(same, (pr - m[:, None]) ** 2, torch.zeros_like(pr)).sum(1) / n_same
            ok = same.sum(1) >= 4
            wb = within.repeat_interleave(X, 0)[br_x]
            row["fine"] = float((v[ok].sqrt() / wb[ok]).mean()) if ok.any() else float("nan")
        return row

    out = {"task": args.task, "network_path": args.network_path or cfg.base_policy_path, "K": K, "H": H, "A": A,
           "n_states": S, "n_branching": int(branching.sum()), "cover_ref": cref, "n_x": X, "n_w": W, "n_ref": R,
           "by_scale": {}, "sphere_k0": None, "rl_ref": RL_REF.get(args.task), "seconds": None}  # fmt: skip
    for c in args.scales:
        rows = []
        for k in range(K):
            row = measure(decode(model, s_w, xT_w, k, c * u))
            rows.append(row)
            print(f"c={c:g} k={k:2d} " + " ".join(f"{n}={v:.3f}" for n, v in row.items()), flush=True)
        out["by_scale"][f"{c:g}"] = rows
    # sphere control at k=0: direction of the box noise, length of a normal start noise
    w_sph = u * (D**0.5 / u.flatten(1).norm(dim=1).clamp_min(1e-8)).view(-1, 1, 1)
    out["sphere_k0"] = measure(decode(model, s_w, xT_w, 0, w_sph))
    print("sphere k=0 " + " ".join(f"{n}={v:.3f}" for n, v in out["sphere_k0"].items()), flush=True)

    # rank agreement with the RL results
    if out["rl_ref"]:
        from scipy.stats import spearmanr

        agree = {}
        for when, ref_k in out["rl_ref"].items():
            ks = sorted(ref_k)
            rl = [ref_k[k] for k in ks]
            for m in ("cover", "flip", "shift"):
                vals = [out["by_scale"]["1"][k].get(m, np.nan) for k in ks]
                if np.all(np.isfinite(vals)):
                    agree[f"{m}_vs_rl_{when}"] = float(spearmanr(vals, rl).correlation)
        out["spearman_c1"] = agree
        print("Spearman (c=1) " + json.dumps({k: round(v, 2) for k, v in agree.items()}), flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    json.dump(out, open(os.path.join(args.out_dir, f"windows_{args.task}.json"), "w"), indent=1)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = ["cover", "trap", "out"] + (["flip", "fine"] if out["n_branching"] else [])
    fig, ax = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.4))
    for c, ls in zip(out["by_scale"], ("-", "--", ":")):
        for a_, m in zip(ax, panels):
            a_.plot(range(K), [r[m] for r in out["by_scale"][c]], "o" + ls, color="#1f4e79", ms=3, label=f"box x{c}")
    for a_, m in zip(ax, panels):
        a_.plot([0], [out["sphere_k0"].get(m, np.nan)], "s", color="#c0392b", ms=6, label="k=0 sphere")
        a_.set(xlabel="injection step k", title=m)
        a_.spines[["top", "right"]].set_visible(False)
    if out["rl_ref"]:
        tw = ax[0].twinx()
        for (when, ref_k), col in zip(out["rl_ref"].items(), ("#7f8c8d", "#27ae60")):
            ks = sorted(ref_k)
            tw.plot(ks, [ref_k[k] for k in ks], "^-", color=col, ms=4, lw=1, label=f"RL success {when}")
        tw.set_ylim(0, 1)
        tw.legend(frameon=False, fontsize=7, loc="lower left")
    ax[0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{args.task}: {S} visited states, {out['n_branching']} with two groups of chunks, no RL")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, f"windows_{args.task}.png"), dpi=150)
    print("RM_WINDOWS_DONE", args.task, f"{out['seconds']}s", flush=True)


if __name__ == "__main__":
    main()
