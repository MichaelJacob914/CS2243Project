"""Stage 1 on the gait model: at which sampling step is each feature of a sample fixed?

Same two measurements and the same estimators as exp14 (scripts/exp14/windows.py, imported from there):

  plan form (open fraction)   Run B unconstrained chains from pure noise. At step k, replace the chain's own implied
                              noise by fresh noise (x_k' = sqrt(ab_k) x0_hat_{k-1} + sqrt(1 - ab_k) eps), finish the
                              chain, repeat C times. O_f(k) = mean_b Var_c f / Var_fresh f. O = 1: feature f is still
                              open at step k; O = 0: already fixed. This is the measurement that matches steering,
                              because steering also acts on the model's own half-finished sample.
  forward-reverse (resolved)  Take P finished samples, re-noise each to step s, regenerate M times.
                              R_f(s) = between-sample share of the variance (ICC form).

Each is run on the model and on the Gaussian baseline: a Gaussian with the mean and covariance of the model's own
samples, pushed through the identical sampler with its exact clean-estimate predictor. A feature that is fixed
earlier than under the Gaussian baseline is one the model commits to early.

Features: scalars of the unnormalised window (speed, cadence, peak vertical force, knee range, flight fraction,
double-support fraction) and linear vector features of the normalised window (whole window, kinematic channels,
force channels, per-channel time average, slow / middle / fast time bands).

Run:  python -I motion/stage1_windows.py --gd-root <clone> --features <gd_features/v1> --exp14 scripts/exp14 --out <dir>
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
import smoke

KS = tuple(range(0, 21)) + (22, 25, 30, 35, 40, 45, 49)
SCALARS = ("speed", "cadence_spm", "peak_vgrf_bw", "knee_rom_deg", "flight_frac", "double_support_frac",
           "stance_frac", "loading_rate_bw_s", "trunk_sway_deg")
SUBSPACE_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
VECTORS = ("whole", "kinematics", "forces", "mean", "slow", "middle", "fast")
LABEL = {"speed": "speed", "cadence_spm": "cadence", "peak_vgrf_bw": "peak vertical force", "knee_rom_deg": "knee range",
         "flight_frac": "flight fraction", "double_support_frac": "double support", "stance_frac": "stance fraction",
         "loading_rate_bw_s": "loading rate", "trunk_sway_deg": "trunk sway", "whole": "whole window",
         "kinematics": "all motion channels", "forces": "all force channels", "mean": "time averages",
         "slow": "slow time band", "middle": "middle time band", "fast": "fast time band"}


def all_feats(model, x_norm: torch.Tensor) -> dict:
    """x_norm (N, 150, 63) on any device -> {name: (N,) or (N, d) float64 numpy}."""
    win = model.unnormalize(x_norm.to(model.device)).cpu().numpy()
    f = gd.features(win)
    out = {k: np.asarray(f[k], dtype=np.float64) for k in SCALARS}
    xc = x_norm.detach().float().cpu()
    out["whole"] = xc.flatten(1).numpy().astype(np.float64)
    out["kinematics"] = xc[..., gd.KINEMATIC_COLS].flatten(1).numpy().astype(np.float64)
    out["forces"] = xc[..., gd.FORCE_COLS].flatten(1).numpy().astype(np.float64)
    for k, v in gd.dct_bands(xc).items():
        out[k] = v.numpy().astype(np.float64)
    return out


def tvar(f: np.ndarray) -> float:
    """Total variance of a feature over fresh samples: sum over dimensions, ddof 1, NaN-aware for scalars."""
    if f.ndim == 1:
        g = f[np.isfinite(f)]
        return float(g.var(ddof=1)) if len(g) > 2 else float("nan")
    return float(f.var(0, ddof=1).sum())


def within(f_c: list) -> np.ndarray:
    """f_c: list over C regenerations of (B,) or (B, d) -> within-base variance (B,), summed over dimensions."""
    a = np.stack(f_c, 1)                                           # (B, C) or (B, C, d)
    if a.ndim == 2:
        ok = np.isfinite(a).sum(1) >= 2
        with np.errstate(all="ignore"):
            v = np.nanvar(a, axis=1, ddof=1)
        return np.where(ok, v, np.nan)
    return a.var(1, ddof=1).sum(-1)


def chunked(fn, n, size):
    return torch.cat([fn(i, min(i + size, n)) for i in range(0, n, size)])


def plan_form(model, B, C, ks, seed, chunk, tag):
    """-> fresh features {name: (B,...)}, within {name: (len(ks), B)}."""
    g = torch.Generator().manual_seed(seed)
    x_T = torch.randn((B, gd.WINDOW, 63), generator=g)
    finals, x0s = [], []
    for i in range(0, B, chunk):
        f, x0 = model.sample(x_T=x_T[i:i + chunk], return_x0s=True)
        finals.append(f.cpu())
        x0s.append(x0)
    finals, x0s = torch.cat(finals), torch.cat(x0s)               # x0s (B, 50, 150, 63) on cpu
    w = {k: [] for k in SCALARS + VECTORS}
    t0 = time.time()
    for k in ks:
        reg = {name: [] for name in w}
        for c in range(C):
            gc = torch.Generator().manual_seed(seed * 100003 + 1000 * k + c + 1)
            if k == 0:
                out = chunked(lambda a, b: model.sample(b - a, generator=gc).cpu(), B, chunk)
            else:
                out = chunked(lambda a, b: model.sample(x_ref=x0s[a:b, k - 1], start=k, generator=gc).cpu(), B, chunk)
            f = all_feats(model, out)
            for name in reg:
                reg[name].append(f[name])
        for name in w:
            w[name].append(within(reg[name]))
        print(f"  [{tag}] chain injection at step {k:2d} done ({time.time() - t0:.0f} s)", flush=True)
    return all_feats(model, finals), {k: np.stack(v) for k, v in w.items()}


def forward_reverse(model, clean, levels, M, seed, chunk, tag, tv):
    """clean (P, 150, 63) normalised finished samples -> {name: {"R": (L,), "O": (L,)}}: exp14's resolved fraction
    R (between-sample share of the variance) and open fraction O = mean_i Var_j f_ij / Var_fresh f (its plan form)."""
    P = len(clean)
    R = {k: [] for k in SCALARS + VECTORS}
    O = {k: [] for k in SCALARS + VECTORS}
    t0 = time.time()
    for s in levels:
        reg = {name: [] for name in R}
        for m in range(M):
            gm = torch.Generator().manual_seed(seed * 7919 + 1000 * (s + 1) + m)
            if s < 0:      # the schedule's top noise level with the clip's signal left in (t = 999)
                out = chunked(lambda a, b: model.sample(x_ref=clean[a:b], start=0, renoise0=True, generator=gm).cpu(), P, chunk)
            else:
                out = chunked(lambda a, b: model.sample(x_ref=clean[a:b], start=s, generator=gm).cpu(), P, chunk)
            f = all_feats(model, out)
            for name in reg:
                reg[name].append(f[name])
        for name in R:
            a = np.stack(reg[name], 1)                              # (P, M) or (P, M, d)
            if a.ndim == 2:
                ok = np.isfinite(a).all(1)
                a = a[ok][..., None] if ok.sum() > 3 else None
            if a is None:
                R[name].append(float("nan"))
                O[name].append(float("nan"))
                continue
            fbar = a.mean(1)
            wvar = a.var(1, ddof=1).sum(-1)
            Sb, W = fbar.var(0, ddof=1).sum(), wvar.mean()
            between = Sb - W / M
            R[name].append(float(between / (between + W)) if between + W > 1e-12 else float("nan"))
            O[name].append(float(W / tv[name]) if tv[name] > 1e-12 else float("nan"))
        print(f"  [{tag}] re-noise finished samples, level {s:3d} done ({time.time() - t0:.0f} s)", flush=True)
    return {k: {"R": R[k], "O": O[k]} for k in R}


def noise_subspace(model, V, tv, B, C, Ks, seed, chunk):
    """Which part of the STARTING noise decides each feature? Resample the starting noise only inside the span of
    the top-K principal directions of the model's samples ("inside"), or everywhere except that span ("outside"),
    run the whole chain, and measure the open fraction of every feature. V: (k, D) orthonormal rows."""
    g = torch.Generator().manual_seed(seed + 77)
    xt = torch.randn((B, gd.WINDOW * 63), generator=g)
    V = V.cpu()
    out = {"Ks": [k for k in Ks if k <= len(V)], "inside": {n: [] for n in SCALARS + VECTORS}, "outside": {n: [] for n in SCALARS + VECTORS}}
    t0 = time.time()
    for K in out["Ks"]:
        VK = V[:K]
        for mode in ("inside", "outside"):
            reg = {n: [] for n in SCALARS + VECTORS}
            for c in range(C):
                gc = torch.Generator().manual_seed(seed * 31 + 1000 * K + c + (0 if mode == "inside" else 500000))
                eps = torch.randn(xt.shape, generator=gc)
                new = xt + ((eps - xt) @ VK.T) @ VK if mode == "inside" else eps + ((xt - eps) @ VK.T) @ VK
                new = new.view(B, gd.WINDOW, 63)
                res = chunked(lambda i, j: model.sample(x_T=new[i:j]).cpu(), B, chunk)
                f = all_feats(model, res)
                for n in reg:
                    reg[n].append(f[n])
            for n in reg:
                with np.errstate(all="ignore"):
                    out[mode][n].append(float(np.nanmean(within(reg[n])) / tv[n]))
        print(f"  starting noise, top {K:4d} directions: open fraction inside | outside  " + "  ".join(
            f"{LABEL[n]} {out['inside'][n][-1]:.2f}|{out['outside'][n][-1]:.2f}" for n in ("speed", "cadence_spm", "peak_vgrf_bw", "fast"))
            + f"  ({time.time() - t0:.0f} s)", flush=True)
    return out


def decided_stats(x, open_curves, W, rng, n_boot=500):
    """open_curves: within (L, B) and total variance -> decided = 1 - O with exp14's monotone smoothing + midpoint
    (first crossing of 0.5), and a bootstrap over base chains."""
    wv, tv = open_curves
    O = np.nanmean(wv, 1) / tv
    dec = W.monotone(1.0 - O)
    mid = W.crossing(np.asarray(x, float), dec, 0.5)[0]
    B = wv.shape[1]
    idx = rng.integers(0, B, size=(n_boot, B))
    boots = 1.0 - np.nanmean(wv[:, idx], 2).T / tv                 # (n_boot, L)
    mids = W.crossing(np.asarray(x, float), W.monotone(boots), 0.5)[0]
    with np.errstate(all="ignore"):
        lo, hi = np.nanpercentile(mids, [2.5, 97.5]) if np.isfinite(mids).any() else (np.nan, np.nan)
    return {"open": O.tolist(), "decided": dec.tolist(), "midpoint": float(mid), "midpoint_ci": [float(lo), float(hi)],
            "midpoint_defined_frac": float(np.isfinite(mids).mean())}


def figure(path, res, ks, levels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, INK, INK2, GRID = smoke.SLOTS, smoke.INK, smoke.INK2, smoke.GRID
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                         "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    fig, ax = plt.subplots(2, 3, figsize=(14.5, 8.2), dpi=110)
    groups = [("speed", "cadence_spm", "peak_vgrf_bw", "knee_rom_deg", "flight_frac"), ("mean", "slow", "middle", "fast")]
    for col, names in enumerate(groups):
        a = ax[0, col]
        for name, c in zip(names, S):
            a.plot(ks, res["plan"]["model"][name]["decided"], color=c, lw=2, label=LABEL[name])
            a.plot(ks, res["plan"]["gauss"][name]["decided"], color=c, lw=1.2, ls=(0, (4, 3)))
        a.axhline(0.5, color=INK2, lw=0.8)
        a.set(title=("Model's own sampling: gait features" if col == 0 else "Model's own sampling: time bands"),
              xlabel="sampling step at which fresh noise is injected", ylabel="fraction already fixed")
        a.set_ylim(-0.05, 1.05)
        a.legend(frameon=False, fontsize=8, loc="lower right", title="solid: model, dashed: Gaussian baseline", title_fontsize=7.5)
        b = ax[1, col]
        xs = list(range(len(levels)))
        for name, c in zip(names, S):
            b.plot(xs, res["forward_reverse"]["model"][name]["R"], color=c, lw=2, marker="o", ms=4, label=LABEL[name])
            b.plot(xs, res["forward_reverse"]["gauss"][name]["R"], color=c, lw=1.2, ls=(0, (4, 3)))
        b.set_xticks(xs)
        b.set_xticklabels(["top" if s < 0 else str(s) for s in levels], fontsize=7.5)
        b.set(title="Finished samples re-noised and regenerated", xlabel="step re-noised to (top = highest noise level, signal kept)",
              ylabel="fraction kept")
        b.set_ylim(-0.05, 1.05)
    a = ax[0, 2]
    names = list(SCALARS) + ["mean", "slow", "middle", "fast", "whole"]
    y = np.arange(len(names))[::-1]
    for off, key, c in ((0.17, "model", S[0]), (-0.17, "gauss", INK2)):
        mids = [res["plan"][key][n]["midpoint"] for n in names]
        cis = [res["plan"][key][n]["midpoint_ci"] for n in names]
        a.errorbar(mids, y + off, xerr=[[max(m - lo, 0) if np.isfinite(m) else 0 for m, (lo, hi) in zip(mids, cis)],
                                        [max(hi - m, 0) if np.isfinite(m) else 0 for m, (lo, hi) in zip(mids, cis)]],
                   fmt="o", color=c, ms=6, lw=1.4, label=("model" if key == "model" else "Gaussian baseline"))
    a.set_yticks(y)
    a.set_yticklabels([LABEL[n] for n in names])
    a.grid(axis="y", visible=False)
    a.set(title="Step by which half of each feature is fixed", xlabel="sampling step (95% interval over chains)")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    a = ax[1, 2]
    sc = res["speed_cadence"]
    a.scatter(sc["data_speed"], sc["data_cadence"], s=14, color=INK2, alpha=0.5, linewidths=0, label="measured clips")
    a.scatter(sc["model_speed"], sc["model_cadence"], s=14, color=S[0], alpha=0.5, linewidths=0, label="model samples")
    a.set(title="Does the model tie cadence to speed?", xlabel="speed (heights per second)", ylabel="cadence (steps per minute)")
    a.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--exp14", required=True, help="scripts/exp14 (the team's estimator code)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.exp14)
    import windows as W                                            # exp14/windows.py: monotone, crossing (numpy only)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = gd.GaitDiffusion(a.gd_root, device=dev)
    dry = a.dry
    B, C, M, P, NF = (6, 2, 2, 6, 48) if dry else (256, 8, 8, 288, 4096)
    ks = (0, 1, 3, 10) if dry else KS
    levels = (-1, 1, 5) if dry else (-1, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40)
    chunk = 64 if dry else 512
    rng = np.random.default_rng(a.seed)
    print(f"device {dev}; B {B} C {C} M {M} P {P} fresh {NF}", flush=True)

    # fresh model samples: total variances, the Gaussian baseline's mean and covariance, speed-cadence relation
    t0 = time.time()
    g = torch.Generator().manual_seed(a.seed + 11)
    fresh = chunked(lambda i, j: model.sample(j - i, generator=g).cpu(), NF, chunk)
    ffresh = all_feats(model, fresh)
    print(f"fresh samples: {time.time() - t0:.0f} s; periodic gait in {np.isfinite(ffresh['cadence_spm']).mean():.2f}", flush=True)
    t0 = time.time()
    gnet = gd.GaussX0(fresh.to(dev), model.ac, rank=min(2048, NF - 1)).to(dev)
    gauss = model.with_net(gnet)
    gfresh_x = chunked(lambda i, j: gauss.sample(j - i, generator=g).cpu(), NF, chunk)
    gffresh = all_feats(model, gfresh_x)
    print(f"Gaussian baseline fitted and sampled: {time.time() - t0:.0f} s; top eigenvalues {gnet.lam[:4].tolist()}", flush=True)
    tv = {"model": {k: tvar(v) for k, v in ffresh.items()}, "gauss": {k: tvar(v) for k, v in gffresh.items()}}

    res = {"ks": list(ks), "levels": list(levels), "total_var": tv, "plan": {}, "forward_reverse": {},
           "settings": {"B": B, "C": C, "M": M, "P": P, "fresh": NF, "seed": a.seed}}
    for key, m in (("model", model), ("gauss", gauss)):
        _, wv = plan_form(m, B, C, ks, a.seed, chunk, key)
        res["plan"][key] = {n: decided_stats(ks, (wv[n], tv[key][n]), W, rng) for n in wv}
        json.dump(res, open(os.path.join(a.out, "windows_partial.json"), "w"))
    print("fresh noise injected into the running chain; step by which half is fixed: model | Gaussian baseline", flush=True)
    for n in SCALARS + VECTORS:
        pm, pg = res["plan"]["model"][n], res["plan"]["gauss"][n]
        print(f"  {LABEL[n]:22s} {pm['midpoint']:5.1f} [{pm['midpoint_ci'][0]:.1f}, {pm['midpoint_ci'][1]:.1f}] | "
              f"{pg['midpoint']:5.1f} [{pg['midpoint_ci'][0]:.1f}, {pg['midpoint_ci'][1]:.1f}]", flush=True)

    res["noise_subspace"] = noise_subspace(model, gnet.V, tv["model"], max(B // 2, 4), max(C - 2, 2),
                                           (1, 4) if dry else SUBSPACE_KS, a.seed, chunk)
    json.dump(res, open(os.path.join(a.out, "windows_partial.json"), "w"))

    # forward-reverse: real clips for the model, exact draws for the Gaussian baseline (exp14's design)
    windows, clips, heights = smoke.wang(a.features)
    real = [w for key in sorted(windows) for s in sorted(windows[key]) for w in windows[key][s][:2]]
    sel = rng.permutation(len(real))[:P]
    clean = model.normalize(torch.from_numpy(np.stack([real[i] for i in sel]))).cpu()
    res["forward_reverse"]["model"] = forward_reverse(model, clean, levels, M, a.seed, chunk, "model, real clips", tv["model"])
    res["forward_reverse"]["model_own"] = forward_reverse(model, fresh[:P], levels, M, a.seed, chunk, "model, own samples", tv["model"])
    gclean = gnet.draw(P, generator=torch.Generator().manual_seed(a.seed + 5)).cpu()
    res["forward_reverse"]["gauss"] = forward_reverse(gauss, gclean, levels, M, a.seed, chunk, "gauss", tv["gauss"])

    # speed-cadence relation in the model's own samples against measured clips (heights per second on both sides)
    fr = gd.features(np.stack(real))
    okm, okd = np.isfinite(ffresh["cadence_spm"]), np.isfinite(fr["cadence_spm"])
    def slope(x, y):
        return [float(v) for v in np.polyfit(x, y, 1)] + [float(np.corrcoef(x, y)[0, 1])]
    res["speed_cadence"] = {"model_speed": ffresh["speed"][okm][:600].tolist(), "model_cadence": ffresh["cadence_spm"][okm][:600].tolist(),
                            "data_speed": fr["speed"][okd][:600].tolist(), "data_cadence": fr["cadence_spm"][okd][:600].tolist(),
                            "model_fit_slope_intercept_r": slope(ffresh["speed"][okm], ffresh["cadence_spm"][okm]),
                            "data_fit_slope_intercept_r": slope(fr["speed"][okd], fr["cadence_spm"][okd]),
                            "model_periodic_frac": float(okm.mean())}
    print("speed-cadence fit (slope, intercept, r): model", res["speed_cadence"]["model_fit_slope_intercept_r"],
          "data", res["speed_cadence"]["data_fit_slope_intercept_r"], flush=True)
    json.dump(res, open(os.path.join(a.out, "windows.json"), "w"), indent=1)
    figure(os.path.join(a.out, "windows.png"), res, list(ks), list(levels))
    print("WINDOWS_OK", os.path.join(a.out, "windows.json"), flush=True)


if __name__ == "__main__":
    main()
