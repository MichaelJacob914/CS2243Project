"""exp38 P-C: the uniform noise-authority curve O(k) = V(k) / V(0) per setting, from scripts/exp15/pi05_windows.py
state files (state_XXXX.pkl with the per-k within-x_T variance V, written with --exec_dsrl; older files without V fall
back to the open fraction O, which equals V(k) / V(0) up to the k = 0 within / total ratio, ~1 for full noise).

O(k) is averaged per state over the states of a setting (as exp38 control_authority.py), with a bootstrap 95 % interval
over states; the midpoint is where the mean curve crosses .5 (linear interpolation in k).

Usage (numpy; run in an overlap step):
    python scripts/exp38/uniform_authority_summary.py <windows root> [<root> ...] [--feature exec_dsrl]
Prints one line per setting directory (<suite>_<task>) and writes <root>/uniform_summary_<feature>.json.
"""
import argparse
import glob
import json
import os
import pickle

import numpy as np


def midpoint(curve):
    """First k where the curve falls to .5, linearly interpolated; nan if it never does."""
    for k in range(1, len(curve)):
        if curve[k] <= 0.5 < curve[k - 1]:
            return k - 1 + (curve[k - 1] - 0.5) / (curve[k - 1] - curve[k])
    return float("nan")


def setting_curve(d, feature, n_boot=2000, seed=0):
    rows = []
    for path in sorted(glob.glob(os.path.join(d, "state_*.pkl"))):
        s = pickle.load(open(path, "rb"))
        if "V" in s and feature in s["V"]:
            v = np.asarray(s["V"][feature], float)
            rows.append(v / v[0])
        elif feature in s["O"]:
            rows.append(np.asarray(s["O"][feature], float))
    if not rows:
        return None
    r = np.stack(rows)
    mean = r.mean(0)
    rng = np.random.default_rng(seed)
    boots = np.stack([r[rng.integers(0, len(r), len(r))].mean(0) for _ in range(n_boot)])
    mids = np.array([midpoint(b) for b in boots])
    return {"n_states": len(r), "O": mean.round(4).tolist(),
            "lo": np.percentile(boots, 2.5, 0).round(4).tolist(), "hi": np.percentile(boots, 97.5, 0).round(4).tolist(),
            "mid": round(float(midpoint(mean)), 3),
            "mid_ci": [round(float(np.nanpercentile(mids, q)), 3) for q in (2.5, 97.5)]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+")
    p.add_argument("--feature", default="exec_dsrl")
    a = p.parse_args()
    for root in a.roots:
        out = {}
        for d in sorted(glob.glob(os.path.join(root, "*"))):
            if not os.path.isdir(d):
                continue
            c = setting_curve(d, a.feature)
            if c is None:
                continue
            out[os.path.basename(d)] = c
            print(f"{root.rstrip('/').split('/')[-2]}/{os.path.basename(root.rstrip('/'))} {os.path.basename(d):<28} "
                  f"n {c['n_states']:>3} mid {c['mid']:.2f} [{c['mid_ci'][0]:.2f}, {c['mid_ci'][1]:.2f}]  O "
                  + " ".join(f"{x:.2f}" for x in c["O"]), flush=True)
        json.dump({"feature": a.feature, "settings": out}, open(os.path.join(root, f"uniform_summary_{a.feature}.json"), "w"),
                  indent=1)


if __name__ == "__main__":
    main()
