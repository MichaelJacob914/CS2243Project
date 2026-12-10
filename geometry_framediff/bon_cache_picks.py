"""Cache the backbones that best-of-N selects, so the field's designability test can be run on them.

best_of_n.py scored branches and threw the frames away. designability.py reads <arms-dir>/<arm>.npz with
q (B, L, 4) and x (B, L, 3), so this regenerates the branches with the SAME seeds as best_of_n.py, applies the
same selection rule, and writes the kept backbones in that format. The reported hit of each cached arm is printed
and stored so it can be checked against the published best_of_n numbers before any designability claim is made.

Arms written (helix goal):
  base                 the unbranched run (designability reference, same frames best_of_n compared against)
  bon_k<k>_oracle      best of N among FINISHED branches at step k
  bon_k<k>_none        the FIRST branch at step k, no selection: the control for what branching alone does
                       (best_of_n found this lowers helix at steps 10-20, -0.41 and -0.45 of the request)

Run:  python -I geometry_framediff/bon_cache_picks.py --fd-root <clone> --cache <igso3> --out <dir> --seed 0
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

HELIX_REQUEST = 0.10
ORACLE_STEPS = (0, 30)          # the headline arms: +0.86 and +0.87 of the request
NONE_STEPS = (10, 20)           # branching-alone control, where it lowers helix


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--L", type=int, default=100)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--N", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--noise-scale", type=float, default=FD.NOISE_SCALE)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = FD.FrameDiff(a.fd_root, a.cache, dev)
    L, T, ns_ = a.L, a.T, a.noise_scale
    oracle_steps, none_steps, N = ORACLE_STEPS, NONE_STEPS, a.N
    if a.dry:
        T, a.n, N = 20, 6, 4
        oracle_steps, none_steps = (0, 6), (6,)
    B = a.n
    ids = np.arange(B)
    ts = m.times(T)
    t0 = time.time()

    base = m.sample(ids, L, T, a.seed, batch=a.batch, noise_scale=ns_, return_x0s=True)
    q_base, x_base, x0s, q0s = base["q"].numpy(), base["x"].numpy(), base["x0s"], base["q0s"]
    val = OB.basic(x_base)["helix_proxy"]
    target = val + HELIX_REQUEST
    np.savez(os.path.join(a.out, "base.npz"), q=q_base, x=x_base)
    print(f"[cache] base: {B} backbones, helix proxy {val.mean():.3f} ({time.time() - t0:.0f} s)", flush=True)

    summary = {"seed": a.seed, "n": B, "L": L, "T": T, "N": N, "helix_request": HELIX_REQUEST, "arms": []}

    for k in sorted(set(oracle_steps) | set(none_steps)):
        qs = np.zeros((N, B, L, 4), np.float32)
        xs = np.zeros((N, B, L, 3), np.float32)
        fin = np.zeros((N, B))
        for c in range(N):
            if k == 0:
                r = m.sample(ids, L, T, a.seed + 7919 * (c + 1), batch=a.batch, noise_scale=ns_)
            else:
                def fn(sl, k=k, c=c):
                    q, x = m.renoise(q0s[sl, k].to(m.device), x0s[sl, k].to(m.device), float(ts[k]),
                                     FD.Streams(a.seed + 20000 + 1000 * c + k, ids[sl]))
                    return m.run(q, x, FD.Streams(a.seed + 600000 + 1000 * c + k, ids[sl]), T, k0=k, noise_scale=ns_)
                r = FD.batched(fn, B, a.batch)
            qs[c], xs[c] = r["q"].numpy(), r["x"].numpy()
            fin[c] = OB.basic(r["x"].numpy())["helix_proxy"]
        ar = np.arange(B)
        wanted = [("oracle", np.abs(fin[:N] - target[None]).argmin(0))] if k in oracle_steps else []
        if k in none_steps:
            wanted.append(("none", np.zeros(B, int)))
        for mode, idx in wanted:
            name = f"bon_k{k:03d}_{mode}"
            q_sel, x_sel = qs[idx, ar], xs[idx, ar]
            np.savez(os.path.join(a.out, f"{name}.npz"), q=q_sel, x=x_sel)
            f = OB.basic(x_sel)
            hit = (f["helix_proxy"] - val) / HELIX_REQUEST
            row = {"arm": name, "step": int(k), "mode": mode, "N": int(N) if mode == "oracle" else 1,
                   "hit": float(hit.mean()), "hit_se": float(hit.std() / np.sqrt(B)),
                   "ca_mae": float(f["ca_mae"].mean()), "clash_rate": float(f["clash_rate"].mean())}
            summary["arms"].append(row)
            print(f"[cache] {name}: hit {row['hit']:+.2f} (se {row['hit_se']:.2f}), CA error {row['ca_mae']:.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
        json.dump(summary, open(os.path.join(a.out, "cached_picks.json"), "w"), indent=1)
    print("CACHE_OK", a.out, flush=True)


if __name__ == "__main__":
    main()
