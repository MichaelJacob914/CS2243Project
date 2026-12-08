"""exp22: the branch-and-select ground truth on D3IL Avoid, one row per (policy, target gap, N, k).

Reads every episodes.csv under ROOT (recursively) written by scripts/exp21/avoid_guidance.py; the policy and target gap
come from the run's meta.json (policy defaults to avoid_m1 for runs before --policy existed). Within a (policy, gap)
the first occurrence of a (condition, episode) wins. Columns: n episodes, target-gap rate, success (env task: gap 5 +
finish), collision rate, mean executed-action change (disp), and the paired gain of the target-gap rate over base.
    python scripts/exp22/truth_table.py ROOT OUT.csv"""

import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np


def load(root):
    cells = defaultdict(dict)  # (policy, mode) -> condition -> episode -> row
    for f in sorted(glob.glob(os.path.join(root, "**", "episodes.csv"), recursive=True)):
        meta = json.load(open(os.path.join(os.path.dirname(f), "meta.json")))
        key = (meta.get("policy", "avoid_m1"), int(meta["mode"]))
        for r in csv.DictReader(open(f)):
            cells[key].setdefault(r["condition"], {}).setdefault(r["episode"], r)
    return cells


def table(cells):
    out = []
    for (policy, mode), conds in sorted(cells.items()):
        base = conds.get("base")
        if not base:
            continue
        for c, v in conds.items():
            name, _, val = c.partition(":")
            if not (c == "base" or name.startswith("b")):
                continue
            keys = [e for e in v if e in base]
            g = lambda k: np.array([float(v[e][k]) for e in keys])  # noqa: E731
            d = g("target_mode") - np.array([float(base[e]["target_mode"]) for e in keys])
            out.append(dict(policy=policy, mode=mode, N=1 if c == "base" else int(val),
                            k=-1 if c == "base" else int(name[1:]), n=len(keys), target=g("target_mode").mean(),
                            success=g("success").mean(), collided=g("collided").mean(), disp=np.nanmean(g("disp")),
                            gain=d.mean(), se=d.std(ddof=1) / math.sqrt(len(d))))
    return out


def gradient_best(cells):
    """(policy, mode) -> (best gradient condition, its paired target-rate gain, its collision rate)."""
    out = {}
    for (policy, mode), conds in sorted(cells.items()):
        base = conds.get("base")
        best = None
        for c, v in conds.items():
            if c == "base" or c[0] in "br":
                continue
            keys = [e for e in v if e in base]
            gain = np.mean([float(v[e]["target_mode"]) - float(base[e]["target_mode"]) for e in keys])
            coll = np.mean([float(v[e]["collided"]) for e in keys])
            if best is None or gain > best[1]:
                best = (c, gain, coll)
        if best:
            out[(policy, mode)] = best
    return out


def main():
    cells = load(sys.argv[1])
    for (p, m), (c, g, coll) in gradient_best(cells).items():
        print(f"gradient best {p} gap {m}: {c} gain {g:+.3f} collided {coll:.2f}")
    rows = table(cells)
    with open(sys.argv[2], "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for (p, m) in sorted({(r["policy"], r["mode"]) for r in rows}):
        sub = [r for r in rows if r["policy"] == p and r["mode"] == m and r["N"] > 1]
        base = [r for r in rows if r["policy"] == p and r["mode"] == m and r["N"] == 1][0]
        print(f"\n== {p} gap {m}: base target {base['target']:.3f}, collided {base['collided']:.3f}")
        for N in sorted({r["N"] for r in sub}):
            rr = sorted([r for r in sub if r["N"] == N], key=lambda r: r["k"])
            best = max(rr, key=lambda r: r["target"])
            print(f"N={N:>2} best k{best['k']} ({best['target']:.3f}) | " + " ".join(
                f"k{r['k']}:{r['target']:.2f}/{r['collided']:.2f}/{r['disp'] * 1e3:.2f}" for r in rr))


if __name__ == "__main__":
    main()
