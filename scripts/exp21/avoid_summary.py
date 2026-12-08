"""exp21 Avoid summary (scripts/exp21/avoid_guidance.py). Reads ROOT/*/episodes.csv (+ calib.json, timing.json); pairs
every condition with base by episode id across sub-directories (same x_T stream, deterministic reset). Prints per
condition: n, success (= the env's task: mode 5 + finish), paired gain vs base (se), target-mode rate, collision rate,
mean executed-action change (disp), sampler time overhead vs base.
Usage: python scripts/exp21/avoid_summary.py ROOT"""

import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def order(c):
    if c == "base":
        return (0, 0, 0, 0.0)
    name, _, val = c.partition(":")
    if name.startswith("r"):  # exp22 energy-free re-noise conditions
        return (0, 1, int(name[1:]), 0.0)
    if name.startswith("b"):
        return (1, int(val), int(name[1:]), 0.0)
    if name == "all":
        return (3, 0, 99, float(val))
    lo, _, hi = name[1:].partition("-")
    return (2 if not hi else 3, int(lo), int(hi or lo), float(val))


def main():
    root = sys.argv[1]
    rows, timing, lam2t = defaultdict(dict), {}, {}
    for f in sorted(glob.glob(os.path.join(root, "*", "episodes.csv"))):
        d = os.path.dirname(f)
        if os.path.exists(os.path.join(d, "timing.json")):
            timing.update(json.load(open(os.path.join(d, "timing.json"))))
        if os.path.exists(os.path.join(d, "calib.json")):
            for s, by_t in json.load(open(os.path.join(d, "calib.json"))).items():
                for t, c in by_t.items():
                    lam2t[f"{s}:{c['lam']:g}"] = t
        for r in csv.DictReader(open(f)):
            rows[r["condition"]].setdefault(r["episode"], r)
    base = rows["base"]
    tb = timing.get("base")
    print(f"base: success {np.mean([int(r['success']) for r in base.values()]):.3f} ({len(base)} eps)")
    print(f"{'condition':>14} {'tgt':>6} {'n':>4} {'success':>7} {'gain':>7} {'se':>6} {'mode5':>6} {'coll':>6} "
          f"{'disp':>7} {'time+':>6}")
    for c in sorted(rows, key=order):
        v = rows[c]
        keys = [e for e in v if e in base]
        g = lambda k: np.array([float(v[e][k]) for e in keys])  # noqa: E731
        d = g("success") - np.array([float(base[e]["success"]) for e in keys])
        se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        tkey = c if c.startswith("b") or c == "base" else c.split(":")[0] + ":1"
        tover = timing[tkey] / tb - 1 if tb and tkey in timing else float("nan")
        print(f"{c:>14} {lam2t.get(c, ''):>6} {len(keys):>4} {g('success').mean():>7.3f} {d.mean():>+7.3f} {se:>6.3f} "
              f"{g('target_mode').mean():>6.3f} {g('collided').mean():>6.3f} {np.nanmean(g('disp')):>7.4f} "
              f"{tover:>+6.0%}")


if __name__ == "__main__":
    main()
