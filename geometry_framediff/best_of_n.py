"""Best-of-N steering on FrameDiff (no gradients, no training).

At step k of an ordinary run the chain is branched as in the running-chain form of measure_windows.py: the chain's
own clean estimate (predicted frames) is re-noised to step k's noise level with fresh noise and the sampler finishes
the branch (k = 0: a fresh run). Of the first N branches one is kept.

Goals and hit are those of sweep_steering.py, against the unbranched run of the same sample id:
  helix   helix proxy + 0.10            hit = (helix proxy - base) / 0.10
  rg      radius of gyration - 20 %     hit = (Rg_base - Rg) / (0.2 Rg_base)
A branch is scored by how close it comes to the asked value, so hit = 1 is the full request, as for guidance.

  oracle  every branch is finished, the finished backbone closest to the target wins     cost k + N (T - k) steps
  cheap   only the first clean estimate of each branch is scored, the winner is finished  cost about T + N
N = 1 keeps the first branch whatever it is (no selection); the effect of selection is hit(N) - hit(1).

Per step the spread of each feature across branches relative to its spread across samples is stored (the square
root of the open fraction, on the same chains), with the quality of the kept backbones (CA spacing error, clashes)
and their RMSD to the unbranched twin.

Run:  python -I geometry_framediff/best_of_n.py --fd-root <clone> --cache <dir> --out <dir> --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch

import fd as FD
import observables as OB

HELIX_REQUEST, RG_REQUEST = 0.10, 0.20
NS = (1, 2, 4, 8, 16, 32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=int, default=100)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--noise-scale", type=float, default=FD.NOISE_SCALE)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = FD.FrameDiff(a.fd_root, a.cache, dev)
    L, T, ns_ = a.L, a.T, a.noise_scale
    steps = tuple(range(0, T, T // 10))
    ns = NS
    if a.dry:
        T, a.n, ns = 20, 6, (1, 2, 4)
        steps = (0, 4, 10, 16)
    nmax, B = max(ns), a.n
    ids = np.arange(B)
    ts = m.times(T)
    t0 = time.time()

    base = m.sample(ids, L, T, a.seed, batch=a.batch, noise_scale=ns_, return_x0s=True)
    x_base, x0s, q0s = base["x"].numpy(), base["x0s"], base["q0s"]
    fb = OB.basic(x_base)
    val = {"helix": fb["helix_proxy"], "rg": fb["rg"]}
    target = {"helix": val["helix"] + HELIX_REQUEST, "rg": (1.0 - RG_REQUEST) * val["rg"]}
    asked = {"helix": np.full(B, HELIX_REQUEST), "rg": RG_REQUEST * val["rg"]}
    sgn = {"helix": 1.0, "rg": -1.0}
    key = {"helix": "helix_proxy", "rg": "rg"}
    total_sd = {g: float(np.std(val[g])) for g in val}
    print(f"[bon] base: {B} backbones, helix proxy {val['helix'].mean():.3f} (sd {total_sd['helix']:.3f}), Rg "
          f"{val['rg'].mean():.2f} (sd {total_sd['rg']:.2f}), CA error {fb['ca_mae'].mean():.3f} ({time.time() - t0:.0f} s)", flush=True)

    path = os.path.join(a.out, f"best_of_n_s{a.seed}{'_dry' if a.dry else ''}.json")
    res = {"domain": "FrameDiff backbones", "seed": a.seed, "n": B, "L": L, "T": T, "noise_scale": ns_, "ns": list(ns),
           "steps": [int(k) for k in steps], "total_sd": total_sd,
           "base": {k: float(np.mean(v)) for k, v in fb.items()}, "spread": [], "arms": []}

    for k in steps:
        fin = {g: np.zeros((nmax, B)) for g in val}
        est = {g: np.zeros((nmax, B)) for g in val}
        ca_err, clash = np.zeros((nmax, B)), np.zeros((nmax, B))
        xs = np.zeros((nmax, B, L, 3), np.float32)
        for c in range(nmax):
            if k == 0:
                r = m.sample(ids, L, T, a.seed + 7919 * (c + 1), batch=a.batch, noise_scale=ns_, return_x0s=True)
            else:
                def fn(sl, k=k, c=c):
                    q, x = m.renoise(q0s[sl, k].to(m.device), x0s[sl, k].to(m.device), float(ts[k]),
                                     FD.Streams(a.seed + 20000 + 1000 * c + k, ids[sl]))
                    return m.run(q, x, FD.Streams(a.seed + 600000 + 1000 * c + k, ids[sl]), T, k0=k, noise_scale=ns_,
                                 return_x0s=True)
                r = FD.batched(fn, B, a.batch)
            f = OB.basic(r["x"].numpy())
            f0 = OB.basic(r["x0s"][:, 0].numpy())                  # first clean estimate of the branch
            for g in val:
                fin[g][c], est[g][c] = f[key[g]], f0[key[g]]
            ca_err[c], clash[c], xs[c] = f["ca_mae"], f["clash_rate"], r["x"].numpy()
        sp = {"step": int(k), "k_frac": k / T}
        for g in val:
            sp[f"branch_sd_over_total_{g}"] = float(np.sqrt(np.mean(np.var(fin[g], axis=0))) / max(total_sd[g], 1e-9))
            sp[f"estimate_vs_final_r_{g}"] = float(np.corrcoef(est[g].ravel(), fin[g].ravel())[0, 1])
        res["spread"].append(sp)
        ar = np.arange(B)
        for g in val:
            for N in ns:
                picks = {"oracle": np.abs(fin[g][:N] - target[g][None]).argmin(0),
                         "cheap": np.abs(est[g][:N] - target[g][None]).argmin(0)}
                for mode, idx in picks.items():
                    if N == 1 and mode != "oracle":
                        continue
                    hit = sgn[g] * (fin[g][idx, ar] - val[g]) / asked[g]
                    res["arms"].append({
                        "goal": g, "mode": "none" if N == 1 else mode, "N": int(N), "step": int(k), "k_frac": k / T,
                        "hit": float(hit.mean()), "hit_se": float(hit.std() / np.sqrt(B)), "hit_median": float(np.median(hit)),
                        "on_target": float((np.abs(hit - 1.0) <= 0.25).mean()),
                        "ca_mae": float(ca_err[idx, ar].mean()), "clash_rate": float(clash[idx, ar].mean()),
                        "rmsd_to_twin": float(np.mean(OB.kabsch_rmsd(xs[idx, ar], x_base))),
                        "steps_cost": int(k + N * (T - k)) if mode != "cheap" else int(T + N)})
            row = lambda mode: "  ".join(f"N={r['N']}:{r['hit']:+.2f}" for r in res["arms"]
                                         if r["goal"] == g and r["step"] == k and r["mode"] in mode)
            print(f"[bon] {g:5s} step {k:3d}  oracle {row(('none', 'oracle'))}  |  cheap {row(('cheap',))}  |  branch sd/total "
                  f"{sp[f'branch_sd_over_total_{g}']:.2f}, estimate r {sp[f'estimate_vs_final_r_{g}']:.2f} ({time.time() - t0:.0f} s)", flush=True)
        json.dump(res, open(path, "w"), indent=1)
    print("BON_OK", path, flush=True)


if __name__ == "__main__":
    main()
