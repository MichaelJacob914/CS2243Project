"""exp28 summary: robomimic select with the base-policy success critic vs exp23's attractor energy.

Resets and x_T are seeded by episode id, so every select cell is paired with exp23's base episodes (same seeds; exp28
b0 also reruns base, checked to agree). Per task prints paired success gain vs base (± se) by step k (rows) and N
(columns) for: attractor (exp23), critic β=0, critic β=1; then the best cell per energy and the k<7 sign counts used
by the exp28 predictions. Writes OUT/exp28_<task>.csv.
    python scripts/exp28/summary.py OUT"""

import collections
import csv
import glob
import os
import re
import sys

import numpy as np

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
SOURCES = {"attractor": f"{S}/exp23/{{t}}/*", "critic b0": f"{S}/exp28/{{t}}/b0", "critic b1": f"{S}/exp28/{{t}}/b1",
           "critic M100": f"{S}/exp28/scaling/{{t}}/M100", "critic M300": f"{S}/exp28/scaling/{{t}}/M300",
           "critic M1000": f"{S}/exp28/scaling/{{t}}/M1000"}
TRANSPORT = {"attractor": f"{S}/exp23/transport/*", "critic b0": f"{S}/exp28/transport/*"}


def load(pattern):
    """pattern: run dir glob; its n<N> sub-directories (exp28d large-N runs) are read too."""
    rows = collections.defaultdict(dict)
    files = glob.glob(os.path.join(pattern, "episodes.csv")) + glob.glob(os.path.join(pattern, "n*", "episodes.csv"))
    for f in sorted(set(files)):
        for r in csv.DictReader(open(f)):
            rows[r["condition"]].setdefault(r["episode"], int(r["success"]))
    return rows


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for t in ("square", "can", "transport"):
        data = {name: load(p.format(t=t)) for name, p in (TRANSPORT if t == "transport" else SOURCES).items()}
        base = data["attractor"]["base"]
        if "base" in data["critic b0"]:  # same seeds: the rerun base must match exp23's
            same = np.mean([data["critic b0"]["base"][e] == base[e] for e in data["critic b0"]["base"] if e in base])
            print(f"[{t}] exp28 base vs exp23 base, per-episode agreement {same:.3f}")
        print(f"\n## {t}: base success {np.mean(list(base.values())):.3f} ({len(base)} eps)")
        rows = []
        for name, d in data.items():
            cells = {}
            for c, eps in d.items():
                if m := re.fullmatch(r"b(\d+):(\d+)", c):
                    diff = np.array([eps[e] - base[e] for e in eps if e in base], float)
                    cells[int(m[1]), int(m[2])] = (diff.mean(), diff.std(ddof=1) / np.sqrt(len(diff)), len(diff))
            if not cells:
                print(f"{name}: no cells yet")
                continue
            Ns = sorted({n for _, n in cells})
            Ks = sorted({k for k, _ in cells})
            last = max(Ks)
            print(f"\n{name}  (gain vs base ± se)\n k  " + "".join(f"{'N' + str(n):>14}" for n in Ns))
            for k in Ks:
                print(f"k{k} " + "".join(f"{cells[k, n][0]:+8.3f}±{cells[k, n][1]:.3f}" if (k, n) in cells
                                         else f"{'':>14}" for n in Ns))
            best = max(cells, key=lambda x: cells[x][0])
            early = [v[0] for (k, _), v in cells.items() if k < last]
            print(f"best k{best[0]} N{best[1]} {cells[best][0]:+.3f}; k<{last} cells >= 0: {sum(g >= 0 for g in early)}"
                  f"/{len(early)}; best k per N: " + ", ".join(
                      f"N{n} k{max((k for k in Ks if (k, n) in cells), key=lambda k: cells[k, n][0])}" for n in Ns))
            rows += [dict(task=t, energy=name, k=k, N=n, gain=v[0], se=v[1], n=v[2]) for (k, n), v in cells.items()]
        if rows:
            with open(os.path.join(out, f"exp28_{t}.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(sorted(rows, key=lambda r: (r["energy"], r["N"], r["k"])))


if __name__ == "__main__":
    main()
