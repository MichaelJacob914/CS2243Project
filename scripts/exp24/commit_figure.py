"""exp24 figure: when does a frozen policy commit to its decision? Energy-free re-noise at step k (r<k>: one candidate
re-noised at k with fresh noise, no selection) vs base on the same noise stream; the y axis is the fraction of episodes
whose decision differs from base. Decision: D3IL Avoid = level-3 gap reached (mode_l3); pi0.5 LIBERO with a generic
prompt = first object lifted. Step axis normalised to k / (K - 1) (Avoid K = 8, pi0.5 K = 10; 0 = noisiest).
Writes OUT/commitment.png and OUT/commitment.csv.
    python scripts/exp24/commit_figure.py OUT"""

import csv
import glob
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SCR = "/n/netscratch/qianqian_lab/Lab/mgjacob"
SERIES = [  # (label, run directories, decision column, K, colour)
    ("Avoid m1", [f"{SCR}/exp22/commit/avoid_m1"], "mode_l3", 8, "#0b4f9c"),
    ("Avoid m2", [f"{SCR}/exp22/commit/avoid_m2"], "mode_l3", 8, "#257de0"),
    ("Avoid m3", [f"{SCR}/exp22/commit/avoid_m3"], "mode_l3", 8, "#8bbcf0"),
    ("pi0.5 object (generic prompt)", glob.glob(f"{SCR}/pi05/exp21/commit/object/*"), "first_lifted", 10, "#c2410c"),
    ("pi0.5 spatial (generic prompt)", glob.glob(f"{SCR}/pi05/exp21/commit/spatial/*"), "first_lifted", 10, "#f59e5b"),
]


def curve(dirs, col):
    rows = {}
    for d in sorted(dirs):
        for r in csv.DictReader(open(os.path.join(d, "episodes.csv"))):
            key = r.get("episode") or (r["task"], r["init"])
            rows.setdefault(r["condition"], {}).setdefault(key, r[col])
    base, out = rows["base"], []
    for cond, eps in rows.items():
        if cond.startswith("r") and cond[1:].isdigit():
            keys = [e for e in eps if e in base]
            p = sum(eps[e] != base[e] for e in keys) / len(keys)
            out.append((int(cond[1:]), p, math.sqrt(p * (1 - p) / len(keys)), len(keys)))
    return sorted(out)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    table = []
    for label, dirs, col, K, colour in SERIES:
        c = curve(dirs, col)
        x = [k / (K - 1) for k, *_ in c]
        y = [p for _, p, *_ in c]
        se = [s for *_, s, _ in c]
        ax.fill_between(x, [a - 2 * b for a, b in zip(y, se)], [a + 2 * b for a, b in zip(y, se)], color=colour,
                        alpha=0.15, linewidth=0)
        ax.plot(x, y, color=colour, linewidth=2, marker="o", markersize=4, label=label)
        table += [dict(series=label, k=k, k_norm=round(k / (K - 1), 3), p_differs=round(p, 4), se=round(s, 4), n=n)
                  for k, p, s, n in c]
    ax.set_xlabel("re-noise step k / (K - 1)   (0 = noisiest)", fontsize=8)
    ax.set_ylabel("P(decision differs from base)", fontsize=8)
    ax.set_ylim(0, 0.75)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
    ax.tick_params(labelsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.42))
    ax.set_title("Avoid decides late in denoising; pi0.5's object choice barely depends on the noise", fontsize=8.5)
    fig.savefig(os.path.join(out, "commitment.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, "commitment.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("saved", out)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
