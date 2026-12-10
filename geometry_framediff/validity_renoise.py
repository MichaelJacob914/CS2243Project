"""Model-based validity of steered backbones: does the model keep the edit when it regenerates the sample?

Geometric checks (CA spacing, clashes) cannot tell a backbone the model would produce from one that was only pushed
there. This test asks the frozen model itself. For each arm (a steering schedule and a strength) the steered
backbones are generated again (same seeds as the sweep). Each steered backbone and its unsteered twin are then
re-noised to the input of step r with the SAME noise and finished without guidance, M times.

  retention(r)     mean_i [f(regen of steered_i) - f(regen of twin_i)] / mean_i [f(steered_i) - f(twin_i)]
                   share of the steered change in the target feature that survives regeneration from step r.
  natural(r)       slope, across unsteered samples, of f(regen of twin_i) on f(twin_i): how much of a NATURAL
                   difference in the same feature survives the same regeneration.
  relative(r)      retention / natural. Near 1: the edit is kept like a natural property of a sample.
                   Well below 1: the model treats the edit as noise and removes it.
  displacement(r)  Kabsch RMSD between a backbone and its regeneration from step r, steered vs twin. A steered
                   backbone that sits off the model's sample distribution is moved further than its twin.

Run:  python -I geometry_framediff/validity_renoise.py --fd-root <clone> --cache <dir> --out <dir> \
          --results results/geometry_framediff --arms rg:90:100:0.3,rg:0:100:0.3
      (arm = goal:first step:end step:strength[:lookahead], steps out of T; lookahead = fd.FrameDiff.run's
       guide_lookahead, default 0)
"""
from __future__ import annotations

import argparse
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
from xdomain import common as C

TARGET = {"rg": "rg", "helix": "helix_proxy"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--L", type=int, default=100)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-scale", type=float, default=FD.NOISE_SCALE)
    ap.add_argument("--levels", default="30,60,85")
    ap.add_argument("--M", type=int, default=4)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--grad-batch", type=int, default=50)
    ap.add_argument("--name", default="validity")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = FD.FrameDiff(a.fd_root, a.cache, dev)
    L, T, ns, N, M = a.L, a.T, a.noise_scale, a.n, a.M
    ids, ts = np.arange(N), m.times(T)
    levels = [int(v) for v in a.levels.split(",")]
    rid = np.arange(N * M)
    t00 = time.time()

    def cached(name, fn):
        fp = os.path.join(a.out, name + ".npz")
        if os.path.exists(fp):
            d = np.load(fp)
            return d["q"], d["x"]
        r = fn()
        q, x = r["q"].numpy(), r["x"].numpy()
        np.savez(fp + ".tmp.npz", q=q, x=x)
        os.replace(fp + ".tmp.npz", fp)
        return q, x

    def regen(name, q0, x0, r):
        """M regenerations of every sample from step r. Same noise for every arm (streams depend on r only)."""
        fp = os.path.join(a.out, f"{name}_regen{r:03d}.npz")
        if os.path.exists(fp):
            return np.load(fp)["x"]
        qb = torch.from_numpy(q0).repeat_interleave(M, 0)
        xb = torch.from_numpy(x0).repeat_interleave(M, 0)

        def fn(sl):
            q, x = m.renoise(qb[sl].to(m.device), xb[sl].to(m.device), float(ts[r]), FD.Streams(a.seed + 31000 + r, rid[sl]))
            return m.run(q, x, FD.Streams(a.seed + 35000 + r, rid[sl]), T, k0=r, noise_scale=ns)
        x = FD.batched(fn, N * M, a.batch)["x"].numpy()
        np.savez(fp + ".tmp.npz", x=x)
        os.replace(fp + ".tmp.npz", fp)
        return x

    qb0, xb0 = cached("base", lambda: m.sample(ids, L, T, a.seed, batch=a.batch, noise_scale=ns))
    fb = OB.full(xb0)
    rg_target = torch.from_numpy(0.8 * fb["rg"]).float()

    def guide_factory(goal):
        if goal == "rg":
            return lambda sl: (lambda x0, tgt=rg_target[sl].to(m.device): L * (OB.rg_t(x0) - tgt) ** 2)
        return lambda sl: (lambda x0: -(L - 4) * OB.helix_proxy_t(x0))

    base_regen, natural = {}, {}
    for r in levels:
        xr = regen("base", qb0, xb0, r)
        fr = OB.full(xr)
        base_regen[r] = {"x": xr, "f": {k: v.reshape(N, M) for k, v in fr.items()}}
        natural[r] = {k: float(np.polyfit(fb[k], base_regen[r]["f"][k].mean(1), 1)[0]) for k in ("rg", "helix_proxy")}
        natural[r]["displacement"] = float(np.nanmean(OB.kabsch_rmsd(xr, np.repeat(xb0, M, 0))))
        print(f"[validity] unsteered, regenerated from step {r}: natural retention Rg {natural[r]['rg']:.2f}, "
              f"helix {natural[r]['helix_proxy']:.2f}; displacement {natural[r]['displacement']:.2f} A", flush=True)

    rows = []
    for spec in a.arms.split(","):
        parts = spec.split(":")
        goal, k0, k1, s = parts[0], int(parts[1]), int(parts[2]), float(parts[3])
        la = int(parts[4]) if len(parts) > 4 else 0
        name = f"{goal}_{k0:03d}_{k1:03d}_s{s:g}" + (f"_la{la}" if la else "")
        t0 = time.time()
        qs, xs = cached(name, lambda: m.sample(ids, L, T, a.seed, batch=a.grad_batch, noise_scale=ns,
                                               guide=guide_factory(goal), guide_steps=range(k0, k1), guide_scale=s,
                                               guide_lookahead=la))
        fs = OB.full(xs)
        key = TARGET[goal]
        d_steer = fs[key] - fb[key]
        hit = float(np.mean((fb["rg"] - fs["rg"]) / (0.2 * fb["rg"]))) if goal == "rg" else float(np.mean(d_steer) / 0.10)
        row = {"arm": spec, "goal": goal, "first_step": k0, "end_step": k1, "strength": s, "lookahead": la, "hit": hit,
               "helix_frac_gain": float(np.nanmean(fs["helix_frac"] - fb["helix_frac"])),
               "rg_change_rel": float(np.nanmean(fs["rg"] / fb["rg"] - 1.0)),
               "tm_drift": float(np.nanmean(1.0 - OB.tm_score(xs, xb0))),
               "rmsd_to_twin": float(np.nanmean(OB.kabsch_rmsd(xs, xb0))), "ca_mae": float(np.nanmean(fs["ca_mae"])),
               "clash_rate": float(np.nanmean(fs["clash_rate"])), "levels": {}}
        for r in levels:
            xr = regen(name, qs, xs, r)
            fr = {k: v.reshape(N, M) for k, v in OB.full(xr).items()}
            d_regen = fr[key].mean(1) - base_regen[r]["f"][key].mean(1)
            ret = float(np.nanmean(d_regen) / np.nanmean(d_steer)) if abs(np.nanmean(d_steer)) > 1e-9 else float("nan")
            disp = float(np.nanmean(OB.kabsch_rmsd(xr, np.repeat(xs, M, 0))))
            row["levels"][str(r)] = {"retention": ret, "natural": natural[r][key], "relative": ret / natural[r][key],
                                     "displacement": disp, "displacement_twin": natural[r]["displacement"],
                                     "ca_mae_regen": float(np.nanmean(fr["ca_mae"])),
                                     "clash_regen": float(np.nanmean(fr["clash_rate"]))}
        rows.append(row)
        print(f"[validity] {spec}: hit {hit:.2f}, rmsd to twin {row['rmsd_to_twin']:.2f} A | " + " | ".join(
            f"step {r}: kept {row['levels'][str(r)]['retention']:.2f} (natural {natural[r][key]:.2f}), moved "
            f"{row['levels'][str(r)]['displacement']:.2f} A (twin {natural[r]['displacement']:.2f})" for r in levels)
            + f"  [{time.time() - t0:.0f} s]", flush=True)
        C.save_json(os.path.join(a.results, a.name + ".json"),
                    {"domain": "FrameDiff backbones", "n": N, "M": M, "T": T, "noise_scale": ns, "seed": a.seed,
                     "levels": levels, "natural": natural, "rows": rows,
                     "definition": __doc__.split("Run:")[0].strip(), "seconds": round(time.time() - t00, 1)})
    print(f"[validity] done in {time.time() - t00:.0f} s", flush=True)


if __name__ == "__main__":
    main()
