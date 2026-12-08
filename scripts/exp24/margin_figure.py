"""exp24 figure: how far the selection energy can be exploited sets the best branch-and-select step. The energy is the
gap attractor plus an obstacle term (weight 100) whose margin m is swept: m = 0 is the attractor alone (exp21 / exp24
held-out runs), larger m penalises paths that pass closer to obstacles. Per Avoid cell, at N = 16 candidates:
(a) the gain of the best k, (b) that best k, (c) the collision rate of the best k, (d) the gain of k0.
Gains are paired with base by episode id (base from the same run directories). Writes OUT/margin_sweep.{png,csv}.
    python scripts/exp24/margin_figure.py OUT"""

import collections
import csv
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
N = 16
CELLS = {  # cell -> {margin: run-dir globs}; colours follow this order (fixed categorical slots)
    "m1 g5": {0: [f"{S}/exp21/avoid/select", f"{S}/exp21/avoid/m5/select*"],
              .01: [f"{S}/exp22/obstacle_nscan/m01_g5"], .02: [f"{S}/exp24/margin02/m1/m5"],
              .04: [f"{S}/exp22/obstacle_nscan/m04_g5"]},
    "m1 g6": {0: [f"{S}/exp21/avoid/m6/select*"], .02: [f"{S}/exp24/margin02/m1/m6"],
              .04: [f"{S}/exp24/aligned/m1/m6_margin0.04"], .06: [f"{S}/exp24/aligned/m1/m6_margin0.06"]},
    "m2 g5": {0: [f"{S}/exp21/avoid/m2/m5/select"], .02: [f"{S}/exp24/margin02/m2/m5"],
              .04: [f"{S}/exp24/aligned/m2/m5_margin0.04"], .06: [f"{S}/exp24/aligned/m2/m5_margin0.06"]},
    "m2 g7": {0: [f"{S}/exp24/heldout/m2/m7/select"], .02: [f"{S}/exp24/margin02/m2/m7"],
              .04: [f"{S}/exp24/aligned/m2/m7_margin0.04"], .06: [f"{S}/exp24/aligned/m2/m7_margin0.06"]},
    "m3 g5": {0: [f"{S}/exp21/avoid/m3/m5/select"], .01: [f"{S}/exp24/heldout_obst/m3/m5_margin0.01"],
              .02: [f"{S}/exp24/margin02/m3/m5"], .04: [f"{S}/exp24/heldout_obst/m3/m5_margin0.04"]},
    "m3 g8": {0: [f"{S}/exp24/heldout/m3/m8/select"], .01: [f"{S}/exp24/heldout_obst/m3/m8_margin0.01"],
              .02: [f"{S}/exp24/margin02/m3/m8"], .04: [f"{S}/exp24/heldout_obst/m3/m8_margin0.04"]},
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2", "#ec4647"]


def select_table(globs):
    """{k: (paired gain vs base, collision rate)} for b<k>:<N> rows over the merged run dirs."""
    rows = collections.defaultdict(dict)
    for d in sorted(d for g in globs for d in glob.glob(g)):
        for r in csv.DictReader(open(f"{d}/episodes.csv")):
            rows[r["condition"]].setdefault(r["episode"], r)
    base = rows["base"]
    out = {}
    for cond, eps in rows.items():
        m = re.fullmatch(rf"b(\d+):{N}", cond)
        if m:
            keys = [e for e in eps if e in base]
            out[int(m[1])] = (np.mean([int(eps[e]["target_mode"]) - int(base[e]["target_mode"]) for e in keys]),
                              np.mean([int(eps[e]["collided"]) for e in keys]))
    return out


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    table = []
    for cell, runs in CELLS.items():
        for margin, globs in runs.items():
            t = select_table(globs)
            kb = max(t, key=lambda k: t[k][0])
            table.append(dict(cell=cell, margin=margin, best_k=kb, best_gain=round(t[kb][0], 4),
                              best_collision=round(t[kb][1], 4), k0_gain=round(t[0][0], 4),
                              k0_collision=round(t[0][1], 4)))
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.3))
    panels = [("best_gain", "(a) gain of the best k", (-0.05, 0.85)), ("best_k", "(b) best selection step k", (-0.4, 7.4)),
              ("best_collision", "(c) collision rate at the best k", (-0.02, 0.62)),
              ("k0_gain", "(d) gain of k0 (noisiest step)", (-0.35, 0.85))]
    for ax, (key, title, ylim) in zip(axes, panels):
        for c, (cell, color) in enumerate(zip(CELLS, COLORS)):
            rs = [r for r in table if r["cell"] == cell]
            x = [r["margin"] for r in rs]
            y = [r[key] + (0.09 * (c - 2.5) if key == "best_k" else 0) for r in rs]  # small offset: ks are integers
            ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=5, label=cell,
                    markeredgecolor="white", markeredgewidth=1)
        ax.set_title(title, fontsize=9, loc="left")
        ax.set_xlabel("obstacle margin (0 = attractor only)", fontsize=8)
        ax.set_xticks([0, .01, .02, .04, .06], ["0", ".01", ".02", ".04", ".06"], fontsize=8)
        ax.set_ylim(*ylim)
        ax.tick_params(labelsize=8, length=0)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.axhline(0, color="#999999", linewidth=0.8) if key != "best_k" else None
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, ncol=len(CELLS), loc="lower center",
               bbox_to_anchor=(0.5, -0.13), title="Avoid policy, target gap", title_fontsize=8)
    fig.suptitle(f"Branch-and-select at N = {N}: the more the energy penalises crashing paths, the earlier the best "
                 "step and the larger the gain", fontsize=9.5, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "margin_sweep.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, "margin_sweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
