"""exp20 summary: single-step vs multi-step test-time guidance of the robomimic DPPO policies (robomimic_guidance.py).

For each policy directory under ROOT (can, square, transport, td20; a policy may be split over sub-directories such
as a / b and seed replicates a_rep1 / b_rep1), every episodes.csv is read; episodes are paired with base by episode id
WITHIN one directory (same reset and noise seeds), then pooled across directories. Prints per (setting, target): n,
success, paired gain vs base (se), episode-mean action change, E/E0, calibrated lambda, sampler time overhead.
Usage: python scripts/exp19/robomimic_summary.py ROOT"""

import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def order_key(s):
    if s == "all":
        return (2, 0, 0)
    lo, _, hi = s[1:].partition("-")
    return (1 if hi else 0, int(lo), int(hi or lo))


def main():
    root = sys.argv[1]
    for policy in sorted(os.listdir(root)):
        pdir = os.path.join(root, policy)
        files = sorted(glob.glob(os.path.join(pdir, "episodes.csv")) + glob.glob(os.path.join(pdir, "*", "episodes.csv")))
        if not files or policy in ("gate", "smoke"):
            continue
        calib, timing, diffs, succ, disp, er = {}, {}, defaultdict(list), defaultdict(list), defaultdict(list), {}
        eg, eu = defaultdict(list), defaultdict(list)
        base_s = []
        for f in files:
            d = os.path.dirname(f)
            for name, store in (("calib.json", calib), ("timing.json", timing)):
                if os.path.exists(os.path.join(d, name)):
                    store.update(json.load(open(os.path.join(d, name))))
            rows = defaultdict(dict)
            for r in csv.DictReader(open(f)):
                rows[r["condition"]][r["episode"]] = r
            base = rows.get("base", {})
            base_s += [int(r["success"]) for r in base.values()]
            for c, v in rows.items():
                for ep, r in v.items():
                    succ[c].append(int(r["success"]))
                    disp[c].append(float(r["disp"]))
                    if r["energy_guided"] not in ("", "nan"):
                        eg[c].append(float(r["energy_guided"]))
                        eu[c].append(float(r["energy_unguided"]))
                    if ep in base:
                        diffs[c].append(int(r["success"]) - int(base[ep]["success"]))
        if not base_s:
            continue
        print(f"\n== {policy}: base {np.mean(base_s):.3f} ({len(base_s)} eps; dirs: "
              f"{', '.join(os.path.relpath(os.path.dirname(f), pdir) for f in files)})")
        print(f"{'setting':>7} {'tgt':>5} {'lambda':>9} {'n':>4} {'success':>7} {'gain':>7} {'se':>6} {'disp':>6} "
              f"{'E/E0':>6} {'time+':>6}")
        conds = []
        for s, by_t in calib.items():
            for t, c in by_t.items():
                conds.append((float(t), s, f"{s}:{c['lam']:g}", c["lam"]))
        for t, s, cond, lam in sorted(conds, key=lambda x: (x[0], order_key(x[1]))):
            if cond not in succ:
                continue
            dd = np.array(diffs[cond], float)
            se = dd.std(ddof=1) / math.sqrt(len(dd)) if len(dd) > 1 else float("nan")
            ratio = np.mean(eg[cond]) / np.mean(eu[cond]) if eu[cond] and np.mean(eu[cond]) > 0 else float("nan")
            tb = timing.get("base")
            tover = timing.get(s, float("nan")) / tb - 1 if tb and timing.get(s) else float("nan")
            print(f"{s:>7} {t:>5.2f} {lam:>9.4g} {len(succ[cond]):>4} {np.mean(succ[cond]):>7.3f} {dd.mean():>+7.3f} "
                  f"{se:>6.3f} {np.mean(disp[cond]):>6.3f} {ratio:>6.3f} {tover:>+6.0%}")


if __name__ == "__main__":
    main()
