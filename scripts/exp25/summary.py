"""exp25 summary: DSRL learning speed per steering step k on D3IL Avoid cells, next to the two training-free predictions
(exp15 window rule: one k per policy; exp24 aligned select: best k of b<k>:16 with the collision-aware energy).

Per run (eval_summary.csv, deterministic rows, first row per env-step count): AUC = mean det success over the evals
at 1k..LAST env steps (learning speed), and the first env step with det success >= .9. Averaged over seeds.
    python scripts/exp25/summary.py [--root DIR] [--last 15000]"""

import argparse
import collections
import csv
import glob
import os
import re

import numpy as np

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
WINDOW_K = {"m1": 3, "m2": 4, "m3": 4}  # exp15 rule k* = floor(plan midpoint) - 1 (m2 / m3 via log-SNR, approximate)
SELECT_K = {"m1 g5": 3, "m1 g6": 2, "m2 g5": 1, "m2 g7": 4, "m3 g5": 0, "m3 g8": 0}  # exp24, N=16, margin .04


def curve(path, last):
    det = {}
    for r in csv.DictReader(open(path)):
        if r["mode"] == "det":
            det.setdefault(int(r["env_steps"]), float(r["success"]))
    return {s: v for s, v in det.items() if 0 < s <= last}


def stoch_table(root):
    """Stochastic evals (100 episodes; every arm has 8k, finished arms 12k / 15k) per cell and k, seeds side by side.
    The deterministic evals at k0 are degenerate (deterministic policy and reset: all episodes identical, success 0 or
    1), so arms are compared on these."""
    runs = collections.defaultdict(dict)
    for f in glob.glob(f"{root}/avoiding-m*/m*_g*_k*_s*/eval_summary.csv"):
        m = re.fullmatch(r"(m\d)_g(\d)_k(\d)_s(\d+)", os.path.basename(os.path.dirname(f)))
        st = {}
        for r in csv.DictReader(open(f)):
            if r["mode"] == "stoch":
                st.setdefault(int(r["env_steps"]), float(r["success"]))
        runs[f"{m[1]} g{m[2]}", int(m[3])][int(m[4])] = st
    fmt = lambda st, t: f"{st[t]:.2f}" if t in st else "  - "  # noqa: E731
    for cell in sorted({c for c, _ in runs}):
        print(f"== {cell}: window rule k{WINDOW_K[cell[:2]]}, aligned select k{SELECT_K.get(cell, '?')}; "
              "stochastic success at 0 / 8k / 12k / 15k env steps, per seed")
        for k in sorted(k for c, k in runs if c == cell):
            seeds = runs[cell, k]
            print(f"  k{k}: " + " | ".join(f"s{s} " + " ".join(fmt(st, t) for t in (0, 8000, 12000, 15008))
                                          for s, st in sorted(seeds.items()))
                  + f"   mean at 8k {np.mean([st[8000] for st in seeds.values() if 8000 in st]):.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=f"{S}/exp25/dsrl/adsrl")
    p.add_argument("--last", type=int, default=15000)
    p.add_argument("--stoch", action="store_true", help="print the stochastic-eval table instead")
    a = p.parse_args()
    if a.stoch:
        return stoch_table(a.root)
    runs = collections.defaultdict(dict)  # (cell, k) -> {seed: curve}
    for f in glob.glob(f"{a.root}/avoiding-m*/m*_g*_k*_s*/eval_summary.csv"):
        m = re.fullmatch(r"(m\d)_g(\d)_k(\d)_s(\d+)", os.path.basename(os.path.dirname(f)))
        c = curve(f, a.last)
        if c:
            runs[f"{m[1]} g{m[2]}", int(m[3])][int(m[4])] = c
    for cell in sorted({c for c, _ in runs}):
        print(f"== {cell}: window rule k{WINDOW_K[cell[:2]]}, aligned select k{SELECT_K.get(cell, '?')}")
        auc = {}
        for k in sorted(k for c, k in runs if c == cell):
            per_seed = runs[cell, k]
            aucs, firsts = [], []
            for s, c in sorted(per_seed.items()):
                steps = sorted(c)
                aucs.append(np.mean([c[t] for t in steps]))
                firsts.append(next((t for t in steps if c[t] >= 0.9), None))
            auc[k] = np.mean(aucs)
            seen = max(max(c) for c in per_seed.values())
            print(f"  k{k}: AUC {auc[k]:.3f} (seeds {' '.join(f'{x:.2f}' for x in aucs)}; up to {seen} steps), "
                  f"first >= .9 at {firsts}")
        if auc:
            print(f"  best k by AUC: k{max(auc, key=auc.get)}")


if __name__ == "__main__":
    main()
