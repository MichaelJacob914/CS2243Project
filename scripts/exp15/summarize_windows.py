"""Summarize estimate.py outputs: per task/K and feature, where decisions resolve.

For each state and feature, R(k) = 1 - O(k) (decided fraction) is smoothed to be monotone and the step where it
crosses 0.5 is the window midpoint (exp14's curve_stats, crossing interpolated in log-SNR and in k).
Reported: median midpoint over states (policy steer form, plan form, Gaussian null), the share of states where the
midpoint is defined, the share of multimodal states, and the "speciation" log-SNR -ln(lambda_1) of the samples'
top covariance eigenvalue (where a Gaussian of that spread starts to resolve; theory reference, not a fit).

    python scripts/exp15/summarize_windows.py <root>    (root holds config dirs from measure_windows.py; writes summary.json)
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

import paths  # noqa: F401  (sys.path: exp14)
import windows as W  # noqa: E402  exp14


def mids(curves, x):
    R = 1 - np.asarray(curves, float)
    st = W.curve_stats(x, R)
    return st["mid"]


def main(root):
    rows = []
    for d in sorted(glob.glob(f"{root}/*_K*")):
        if not os.path.exists(f"{d}/meta.json"):
            continue
        meta = json.load(open(f"{d}/meta.json"))
        rs = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(f"{d}/state_*.pkl"))]
        if not rs:
            continue
        xl, xk = np.array(meta["logsnr"]), np.arange(meta["K"], dtype=float)
        lam1 = np.array([r["lam"][0] for r in rs])
        feats = sorted({n for r in rs for n in r["O"]["steer"]})
        for f in feats:
            out = {"task": meta["task"], "K": meta["K"], "feature": f}
            have = [r for r in rs if f in r["O"]["steer"]]
            out["n"] = len(have)
            for form in ("steer", "plan", "null_plan"):
                C = np.stack([r["O"][form][f] for r in have if f in r["O"][form]])
                mk, ml = mids(C, xk), mids(C, xl)
                ok = ~np.isnan(mk)
                out[f"{form}_mid_k"] = float(np.median(mk[ok])) if ok.any() else None
                out[f"{form}_mid_logsnr"] = float(np.median(ml[ok])) if ok.any() else None
                out[f"{form}_defined"] = float(ok.mean())
                out[f"{form}_O_median"] = np.round(np.nanmedian(C, 0), 2).tolist()
            rows.append(out)
        print(f"\n== {meta['task']} K={meta['K']}: {len(rs)} states, multimodal {np.mean([r['clustered'] for r in rs]):.2f} "
              f"(null {np.mean([r['null_clustered'] for r in rs]):.2f}), speciation log-SNR -ln(lam1) median "
              f"{np.median(-np.log(lam1)):.2f}; step log-SNR {np.round(xl, 1).tolist()}")
        for o in [r for r in rows if r["task"] == meta["task"] and r["K"] == meta["K"]]:
            fmt = lambda v: "  -  " if v is None else f"{v:5.2f}"
            print(f"  {o['feature']:13s} n={o['n']:3d} | midpoint k: steer {fmt(o['steer_mid_k'])} plan {fmt(o['plan_mid_k'])} "
                  f"null {fmt(o['null_plan_mid_k'])} | log-SNR steer {fmt(o['steer_mid_logsnr'])} null {fmt(o['null_plan_mid_logsnr'])}"
                  f" | defined {o['steer_defined']:.2f}")
            print(f"  {'':13s} open fraction (steer, median) by k: {o['steer_O_median']}")
    json.dump(rows, open(f"{root}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
