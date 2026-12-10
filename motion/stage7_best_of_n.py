"""Stage 7: best-of-N steering on the gait model (no gradients, no training).

At sampling step k the running chain is branched: fresh noise is injected (the clean estimate of step k-1 is
re-noised to step k, the same "chain injection" stage 1 uses to measure when a feature is fixed; k = 0 is a fresh
sample) and the model's own sampler finishes each branch. Of the first N branches one is kept.

Targets are the two of stage 5, asked relative to the unbranched reference sample of the same starting noise:
  speed   +15 % mean forward speed            force   -15 % peak vertical ground force
A branch is scored by how close it comes to the asked value, so hit = 1 is the full asked change, as for guidance.

Three ways to pick the branch, all from the same 32 branches:
  oracle        every branch is finished, the finished sample closest to the target wins   cost k + N (T - k) steps
  oracle_valid  the same, among finished branches that are a gait
  cheap         only the first clean estimate of each branch is scored, the winner is finished   cost about T + N
N = 1 keeps the first branch whatever it is: the no-selection baseline. Because the reference was required to be a
gait and a redrawn branch was not, that baseline is not zero; the effect of selection is hit(N) - hit(1).

Also stored per step: the spread of each feature across branches relative to its spread across samples (the square
root of stage 1's open fraction, measured here on the same chains), and for N = 8 and 32 the hit backed by the rest
of the window (motion given, forces regenerated; or everything but pelvis velocity given, velocity regenerated).

Run:  python -I motion/stage7_best_of_n.py --gd-root <clone> --out <dir> --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import gd

STEPS = (0, 1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 49)
NS = (1, 2, 4, 8, 16, 32)
REL = 0.15
BACKED_NS = (8, 32)


def is_gait(f):
    return np.isfinite(f["step_time_s"]) & (f["peak_vgrf_bw"] > 0.9) & (np.abs(f["mean_vgrf_bw"] - 1.0) < 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = gd.GaitDiffusion(a.gd_root, device=dev)
    T = len(model.times) - 1
    B = 48 if a.dry else 256
    steps = (0, 1, 3, 20) if a.dry else STEPS
    ns = (1, 2, 8) if a.dry else NS
    nmax = max(ns)
    backed_ns = tuple(n for n in BACKED_NS if n in ns)
    shape = (B, gd.WINDOW, 63)
    ir, il, ix = gd.IDX["calcn_r_force_vy"], gd.IDX["calcn_l_force_vy"], gd.IDX["pelvis_tx"]
    t0 = time.time()

    def feats_np(x_norm):
        return gd.features(model.unnormalize(x_norm.to(dev)).cpu().numpy())

    def quick(x_norm):
        """speed and peak force of normalised windows, on the GPU (for the clean estimates)."""
        w = model.unnormalize(x_norm.to(dev))
        return (w[:, :, ix].mean(1).cpu().numpy(),
                (torch.maximum(w[:, :, ir].amax(1), w[:, :, il].amax(1)) / gd.G).cpu().numpy())

    masks = {"force": torch.zeros((1, gd.WINDOW, 63)), "speed": torch.ones((1, gd.WINDOW, 63))}
    masks["force"][..., gd.KINEMATIC_COLS] = 1.0
    masks["speed"][..., gd.PELVIS_VEL_COLS] = 0.0

    def implied(x_norm, task):
        gi = torch.Generator().manual_seed(77 * a.seed + 1)
        out = model.sample(value=x_norm, mask=masks[task].expand(len(x_norm), -1, -1), generator=gi).cpu()
        s, p = quick(out)
        return s if task == "speed" else p

    # ---- reference chains
    gx = torch.Generator().manual_seed(1_000_003 * a.seed + 5)
    x_T = torch.randn(shape, generator=gx)
    with torch.no_grad():
        ref, x0s = model.sample(x_T=x_T, return_x0s=True)
    ref = ref.cpu()
    f_ref = feats_np(ref)
    gait = is_gait(f_ref)
    val = {"speed": f_ref["speed"], "force": f_ref["peak_vgrf_bw"]}
    keep = {"speed": gait & (val["speed"] > 0.3), "force": gait}
    sgn = {"speed": 1.0, "force": -1.0}
    asked = {t: REL * val[t] for t in val}
    target = {t: val[t] * (1.0 + sgn[t] * REL) for t in val}
    imp_ref = {t: implied(ref, t) for t in val}
    total_sd = {t: float(np.std(val[t][keep[t]])) for t in val}
    print(f"reference: {int(gait.sum())} of {B} gait; speed {val['speed'][gait].mean():.3f}, peak force "
          f"{val['force'][gait].mean():.3f} BW ({time.time() - t0:.0f} s)", flush=True)

    path = os.path.join(a.out, f"best_of_n_v2_s{a.seed}{'_dry' if a.dry else ''}.json")
    res = {"seed": a.seed, "B": B, "T": T, "rel": REL, "n_gait": int(gait.sum()),
           "n_keep": {t: int(keep[t].sum()) for t in keep}, "total_sd": total_sd, "steps": list(steps), "ns": list(ns),
           "spread": [], "arms": []}

    for k in steps:
        fin = {"speed": np.zeros((nmax, B)), "force": np.zeros((nmax, B))}     # finished branches
        est = {"speed": np.zeros((nmax, B)), "force": np.zeros((nmax, B))}     # first clean estimate of each branch
        ok = np.zeros((nmax, B), bool)
        outs = []
        for c in range(nmax):
            s = 100003 * a.seed + 1000 * k + c + 1
            z = torch.randn(shape, generator=torch.Generator().manual_seed(s), device="cpu")
            with torch.no_grad():
                if k == 0:
                    x_k = z.to(dev)
                    out = model.sample(x_T=z).cpu()
                else:
                    # the sampler draws this same z first (same seed, same call), so x_k is its starting state
                    x_k = model.q_sample(x0s[:, k - 1].to(dev), model.times[k], z.to(dev))
                    out = model.sample(x_ref=x0s[:, k - 1], start=k, generator=torch.Generator().manual_seed(s)).cpu()
                x0_first, _ = model.predict(x_k, model.times[k])
            est["speed"][c], est["force"][c] = quick(x0_first)
            f = feats_np(out)
            fin["speed"][c], fin["force"][c] = f["speed"], f["peak_vgrf_bw"]
            ok[c] = is_gait(f)
            outs.append(out)
        outs = torch.stack(outs)                                                # (nmax, B, 150, 63)
        sp = {"step": int(k), "t": int(model.times[k]), "valid_branch_frac": float(ok[:, gait].mean())}
        for t in val:
            sp[f"branch_sd_over_total_{t}"] = float(np.sqrt(np.mean(np.var(fin[t][:, keep[t]], axis=0))) / max(total_sd[t], 1e-9))
            sp[f"estimate_vs_final_r_{t}"] = float(np.corrcoef(est[t][:, keep[t]].ravel(), fin[t][:, keep[t]].ravel())[0, 1])
        res["spread"].append(sp)

        for t in val:
            for N in ns:
                d_fin = np.abs(fin[t][:N] - target[t][None])
                d_est = np.abs(est[t][:N] - target[t][None])
                d_val = np.where(ok[:N], d_fin, np.inf)
                picks = {"oracle": d_fin.argmin(0), "cheap": d_est.argmin(0),
                         "oracle_valid": np.where(np.isfinite(d_val.min(0)), d_val.argmin(0), d_fin.argmin(0))}
                for mode, idx in picks.items():
                    if N == 1 and mode != "oracle":
                        continue
                    w = fin[t][idx, np.arange(B)]
                    hit = sgn[t] * (w - val[t]) / asked[t]
                    m = keep[t]
                    row = {"task": t, "mode": "none" if N == 1 else mode, "N": int(N), "step": int(k),
                           "hit": float(hit[m].mean()), "hit_se": float(hit[m].std() / np.sqrt(max(m.sum(), 1))),
                           "hit_median": float(np.median(hit[m])),
                           "on_target": float((np.abs(hit[m] - 1.0) <= 0.25).mean()),
                           "winner_gait": float(ok[idx, np.arange(B)][m].mean()),
                           "no_valid_branch": float((~ok[:N]).all(0)[m].mean()),
                           "steps_cost": int(k + N * (T - k)) if mode != "cheap" else int(T + N)}
                    if N in backed_ns and mode in ("oracle", "cheap"):
                        win = outs[torch.as_tensor(idx), torch.arange(B)]
                        row["backed"] = float((sgn[t] * (implied(win, t) - imp_ref[t]) / asked[t])[m].mean())
                    res["arms"].append(row)
            line = "  ".join(f"N={r['N']}:{r['hit']:+.2f}" for r in res["arms"]
                             if r["task"] == t and r["step"] == k and r["mode"] in ("none", "oracle"))
            cheap = "  ".join(f"N={r['N']}:{r['hit']:+.2f}" for r in res["arms"]
                              if r["task"] == t and r["step"] == k and r["mode"] == "cheap")
            print(f"[{t}] step {k:2d}  oracle {line}  |  cheap {cheap}  |  branch sd/total "
                  f"{sp[f'branch_sd_over_total_{t}']:.2f}, estimate r {sp[f'estimate_vs_final_r_{t}']:.2f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        json.dump(res, open(path, "w"), indent=1)
    print("BON_OK", path, flush=True)


if __name__ == "__main__":
    main()
