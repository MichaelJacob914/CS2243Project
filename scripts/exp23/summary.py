"""exp23 summary: branch-and-select at one denoising step on robomimic (robomimic_guidance.py --select_ks/--select_n).

Reads ROOT/<task>/*/episodes.csv (first occurrence of a (condition, episode) wins). Resets and x_T are seeded by
episode id (verified: the exp23 base reproduces exp20's base episode by episode), so every select condition is paired
with the base rows of any sub-directory. Prints per task a table of paired success gain vs base (se) by step k
(rows) and candidate count N (columns), the best k per N, the fraction of chunks where a non-base candidate was
executed, and the sampler time per chunk relative to base. With --exp20 DIR, also the exp20 gradient rows of the same
task (paired within their own directories) for comparison: the best single step and "all" at each target.
    python scripts/exp23/summary.py ROOT [--exp20 /n/netscratch/.../exp20]"""

import argparse
import csv
import glob
import json
import math
import os
import re
from collections import defaultdict

import numpy as np


def load(task_dir):
    rows = defaultdict(dict)
    files = glob.glob(os.path.join(task_dir, "*", "episodes.csv")) + glob.glob(os.path.join(task_dir, "episodes.csv"))
    for f in sorted(files):
        for r in csv.DictReader(open(f)):
            rows[r["condition"]].setdefault(r["episode"], r)
    return rows


def paired(v, base):
    keys = [e for e in v if e in base]
    d = np.array([int(v[e]["success"]) - int(base[e]["success"]) for e in keys], float)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return d.mean() if len(d) else float("nan"), se, len(d)


def select_table(task, rows):
    base = rows["base"]
    t_base = np.mean([float(r["sample_s"]) for r in base.values()])
    cells = {}
    for c, v in rows.items():
        m = re.fullmatch(r"b(\d+):(\d+)", c)
        if m:
            g, se, n = paired(v, base)
            cells[int(m.group(1)), int(m.group(2))] = (g, se, n, np.mean([float(r["applied"]) for r in v.values()]),
                                                     np.mean([float(r["sample_s"]) for r in v.values()]) / t_base)
    ks, ns = sorted({k for k, _ in cells}), sorted({n for _, n in cells})
    print(f"\n== {task}: base success {np.mean([int(r['success']) for r in base.values()]):.3f} ({len(base)} eps); "
          f"select gain vs base (se), rows k (0 = noisiest), columns N")
    print(f"{'k':>4} " + " ".join(f"{'N=' + str(n):>14}" for n in ns))
    for k in ks:
        print(f"{k:>4} " + " ".join(f"{cells[k, n][0]:>+7.3f} ({cells[k, n][1]:.3f})" if (k, n) in cells
                                    else f"{'':>14}" for n in ns))
    for n in ns:
        col = {k: cells[k, n] for k in ks if (k, n) in cells}
        kb = max(col, key=lambda k: col[k][0])
        print(f"  N={n:<3} best k{kb} {col[kb][0]:+.3f} ({col[kb][1]:.3f}, n={col[kb][2]}); applied "
              f"{np.mean([c[3] for c in col.values()]):.2f}; sampler time {np.mean([c[4] for c in col.values()]):.2f}x")


def exp20_rows(exp20, task):
    """Best single-step and all-steps gradient gain per target in exp20 (paired within each directory)."""
    dirs = [d for d in sorted(glob.glob(os.path.join(exp20, task, "*"))) if os.path.isdir(d)]
    dirs = dirs or [os.path.join(exp20, task)]
    diffs = defaultdict(list)
    for d in dirs:
        f = os.path.join(d, "episodes.csv")
        if not os.path.exists(f):
            continue
        rows = defaultdict(dict)
        for r in csv.DictReader(open(f)):
            rows[r["condition"]][r["episode"]] = r
        base = rows.get("base", {})
        for c, v in rows.items():
            if c != "base":
                diffs[c] += [int(v[e]["success"]) - int(base[e]["success"]) for e in v if e in base]
    if not diffs:
        return
    calib = {}
    for d in dirs:
        p = os.path.join(d, "calib.json")
        if os.path.exists(p):
            for s, by_t in json.load(open(p)).items():
                for t, c in by_t.items():
                    calib[f"{s}:{c['lam']:g}"] = (s, float(t))
    best = defaultdict(lambda: (None, -9.0, 0.0))
    for c, d in diffs.items():
        if c not in calib:
            continue
        s, t = calib[c]
        g, se = np.mean(d), np.std(d, ddof=1) / math.sqrt(len(d))
        key = (t, "all" if s == "all" else ("single" if "-" not in s else None))
        if key[1] and g > best[key][1]:
            best[key] = (s, g, se)
    parts = [f"target {t}: best single {v[0]} {v[1]:+.3f} ({v[2]:.3f})" if kind == "single"
             else f"target {t}: all {v[1]:+.3f} ({v[2]:.3f})" for (t, kind), v in sorted(best.items())]
    print("  exp20 gradient (paired within dirs): " + "; ".join(parts))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--exp20", default=None)
    a = p.parse_args()
    for task in sorted(os.listdir(a.root)):
        rows = load(os.path.join(a.root, task))
        if "base" not in rows or not os.path.isdir(os.path.join(a.root, task)) or task.startswith("smoke"):
            continue
        select_table(task, rows)
        if a.exp20:
            exp20_rows(a.exp20, task)


if __name__ == "__main__":
    main()
