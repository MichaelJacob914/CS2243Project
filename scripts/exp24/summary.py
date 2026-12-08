"""exp24 summary: iterated branch-and-select (s<k1>-<k2>:<n>) vs one-step select (b<k>:<N>) on D3IL Avoid.

Each PANEL is a comma-separated list of run-directory globs on one policy and gap (avoid_guidance.py outputs; first
occurrence of a (condition, episode) wins) and pairs every condition with base by episode id. For each n prints: the best one-step select at N = n and at
the matched compute N = S*n (S stages), the best S-stage select and its steps, and the gain of the S-stage select
whose first step is one-step select's best k at N = n (paired gain vs base, se, collision rate).
Optionally (--fig) saves a k1 x k2 heatmap of the two-stage gains per n.
    python scripts/exp24/summary.py 'DIR_GLOB,DIR_GLOB' [PANEL ...] [--fig OUT.png]"""

import argparse
import csv
import glob
import os
import re

import numpy as np


def load(panel):
    rows = {}
    dirs = sorted(d for pat in panel.split(",") for d in glob.glob(pat))
    for f in [os.path.join(d, "episodes.csv") for d in dirs if os.path.exists(os.path.join(d, "episodes.csv"))]:
        for r in csv.DictReader(open(f)):
            rows.setdefault(r["condition"], {}).setdefault(r["episode"], r)
    base = rows["base"]
    cells = {}
    for cond, eps in rows.items():
        keys = [e for e in eps if e in base]
        d = np.array([int(eps[e]["target_mode"]) - int(base[e]["target_mode"]) for e in keys], float)
        coll = np.mean([int(eps[e]["collided"]) for e in keys])
        cells[cond] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)), coll, len(d))
    return cells, np.mean([int(r["target_mode"]) for r in base.values()])


def one_step(cells, n):
    """{k: cell} of b<k>:<n>."""
    return {int(m.group(1)): c for cond, c in cells.items() if (m := re.fullmatch(rf"b(\d+):{n}", cond))}


def staged(cells, n, stages):
    """{(k1, k2, ...): cell} of s<k1>-<k2>...:<n> with the given number of stages."""
    out = {}
    for cond, c in cells.items():
        m = re.fullmatch(rf"s([\d-]+):{n}", cond)
        if m and len(ks := tuple(map(int, m.group(1).split("-")))) == stages:
            out[ks] = c
    return out


def fmt(c):
    return f"{c[0]:+.3f} ({c[1]:.3f}) coll {c[2]:.2f}" if c else "-"


def best(d):
    return max(d.items(), key=lambda kv: kv[1][0]) if d else (None, None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("panels", nargs="+")
    p.add_argument("--fig", default=None)
    a = p.parse_args()
    panels = []
    for panel in a.panels:
        cells, b = load(panel)
        name = os.path.basename(os.path.dirname(panel.split(",")[-1].rstrip("/")))
        print(f"== {panel}: base target {b:.3f}")
        for n in (2, 4, 8):
            two = staged(cells, n, 2)
            if not two:
                continue
            kb_n, cb_n = best(one_step(cells, n))
            kb_2n, cb_2n = best(one_step(cells, 2 * n))
            ks2, c2 = best(two)
            print(f" n={n}: one-step N={n} best k{kb_n} {fmt(cb_n)} | N={2 * n} best k{kb_2n} {fmt(cb_2n)}")
            ks1, c1 = best({k: c for k, c in two.items() if k[0] == kb_n})
            print(f"       two-stage best s{ks2} {fmt(c2)}; starting at k{kb_n}: best s{ks1} {fmt(c1)}")
            for ks, c in sorted(staged(cells, n, 3).items()):
                print(f"       three-stage s{ks} {fmt(c)} vs one-step N={3 * n} "
                      f"{fmt(best(one_step(cells, 3 * n))[1])}")
            panels.append((f"{name} n={n} (b{2 * n} best {cb_2n[0]:+.2f})"
                           if cb_2n else f"n={n}", two))
    if a.fig and panels:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("gain", ["#ec4647", "#efefef", "#257de0"])
        fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.0), squeeze=False)
        for ax, (title, two) in zip(axes[0], panels):
            g = np.full((8, 8), np.nan)
            for (k1, k2), c in two.items():
                g[k1, k2] = c[0]
            im = ax.imshow(g, cmap=cmap, vmin=-0.9, vmax=0.9)
            i, j = np.unravel_index(np.nanargmax(g), g.shape)
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#222222", linewidth=1.3))
            ax.text(j, i, f"{g[i, j]:+.2f}".replace("+0.", "+."), ha="center", va="center", fontsize=6.5)
            ax.set_title(title, fontsize=8)
            ax.set_xlabel("second step k2", fontsize=8)
            ax.set_ylabel("first step k1", fontsize=8)
            ax.tick_params(labelsize=7)
            for s in ax.spines.values():
                s.set_visible(False)
        cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.025, pad=0.02)
        cb.set_label("gain in target-gap rate vs base", fontsize=8)
        fig.savefig(a.fig, dpi=170, bbox_inches="tight")
        print("saved", a.fig)


if __name__ == "__main__":
    main()
