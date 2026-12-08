"""Compact Avoid table: target-gap gain vs base / collision rate, per select (N x k) and per gradient setting x lambda.
Reads ROOT/*/episodes.csv (avoid_guidance.py runs that pair by episode id; base from any sub-directory).
    python scripts/exp21/avoid_pivot.py ROOT [ROOT ...]"""

import collections
import csv
import glob
import os
import re
import sys

import numpy as np

ORDER = ["k0", "k1", "k2", "k3", "k4", "k5", "k6", "k7", "k2-4", "k6-7", "all"]


def pivot(root):
    rows = {}
    for f in sorted(glob.glob(os.path.join(root, "*", "episodes.csv"))):
        for r in csv.DictReader(open(f)):
            rows.setdefault(r["condition"], {}).setdefault(r["episode"], r)
    base = rows["base"]
    rate = lambda rs, key: np.mean([int(r[key]) for r in rs])  # noqa: E731
    b = rate(base.values(), "target_mode")
    print(f"{root}: base target {b:.3f} coll {rate(base.values(), 'collided'):.3f} (n={len(base)})")
    sel, grad = collections.defaultdict(dict), collections.defaultdict(dict)
    for cond, eps in rows.items():
        cell = (rate(eps.values(), "target_mode") - b, rate(eps.values(), "collided"))
        m = re.fullmatch(r"b(\d+):(\d+)", cond)
        if m:
            sel[int(m.group(2))][int(m.group(1))] = cell
        elif cond != "base" and ":" in cond:
            setting, lam = cond.split(":")
            grad[setting][float(lam)] = cell
    for n in sorted(sel):
        print(f"  select N={n:<3}" + " ".join(f"k{k}:{g:+.2f}/{c:.2f}" for k, (g, c) in sorted(sel[n].items())))
    for s in ORDER:
        if s in grad:
            print(f"  grad {s:<5}" + " ".join(f"{g:+.2f}/{c:.2f}" for _, (g, c) in sorted(grad[s].items())))


if __name__ == "__main__":
    for r in sys.argv[1:]:
        pivot(r)
