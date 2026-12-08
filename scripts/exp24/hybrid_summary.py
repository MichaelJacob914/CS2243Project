"""exp24 summary: select-then-guide (h<k>x<n>@k7:<lam>) vs its two parts on D3IL Avoid cells.

For each cell root (every episodes.csv below it is one policy and gap; first occurrence of a (condition, episode) wins),
pairs every condition with base by episode id and prints, per (k, n) and gradient target (lambda), the paired gain in
the target-gap rate / collision rate of: the hybrid, select alone (b<k>:<n>), and the k7 gradient step alone at the same
lambda. Finishes with the best of each family in the cell.
    python scripts/exp24/hybrid_summary.py CELL_ROOT [CELL_ROOT ...]"""

import csv
import glob
import os
import re
import sys

import numpy as np


def load(root):
    rows = {}
    for f in sorted(glob.glob(os.path.join(root, "**", "episodes.csv"), recursive=True)):
        for r in csv.DictReader(open(f)):
            rows.setdefault(r["condition"], {}).setdefault(r["episode"], r)
    base = rows["base"]
    cells = {}
    for cond, eps in rows.items():
        keys = [e for e in eps if e in base]
        gain = np.mean([int(eps[e]["target_mode"]) - int(base[e]["target_mode"]) for e in keys])
        cells[cond] = (gain, np.mean([int(eps[e]["collided"]) for e in keys]))
    return cells, np.mean([int(r["target_mode"]) for r in base.values()])


def fmt(c):
    return f"{c[0]:+.2f}/{c[1]:.2f}" if c else "   -     "


def main():
    for root in sys.argv[1:]:
        cells, b = load(root)
        hyb = {(int(m[1]), int(m[2]), m[3]): c for cond, c in cells.items()
               if (m := re.fullmatch(r"h(\d+)x(\d+)@k7:(.+)", cond))}
        if not hyb:
            print(f"== {root}: no hybrid rows yet")
            continue
        lams = sorted({lam for *_, lam in hyb}, key=float)
        print(f"== {root}: base target {b:.3f}; cells gain/collision; lambdas {lams}")
        print(f"{'k,n':>6} {'select':>10} " + " ".join(f"{'k7@' + lam:>11} {'hybrid':>10}" for lam in lams))
        for k, n in sorted({(k, n) for k, n, _ in hyb}):
            print(f"{f'{k},{n}':>6} {fmt(cells.get(f'b{k}:{n}')):>10} " + " ".join(
                f"{fmt(cells.get(f'k7:{lam}')):>11} {fmt(hyb.get((k, n, lam))):>10}" for lam in lams))
        fam = {"select": {c: v for c, v in cells.items() if re.fullmatch(r"b\d+:\d+", c)},
               "gradient": {c: v for c, v in cells.items() if re.fullmatch(r"(k[\d-]+|all):[\d.e+]+", c)},
               "hybrid": {c: v for c, v in cells.items() if c.startswith("h")}}
        top = {name: max(d, key=lambda c: (d[c][0], -d[c][1])) for name, d in fam.items() if d}  # ties: fewer crashes
        print("  best: " + "; ".join(f"{name} {c} {fmt(fam[name][c])}" for name, c in top.items()))


if __name__ == "__main__":
    main()
