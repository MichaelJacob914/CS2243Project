"""exp26 figure: select with the learned-value energy E = -Q(s, a) on D3IL Avoid gap 5, gain vs N per branch step k.

Rows: the critic's source (DSRL trained at k0 = broad action data, at k6 = narrow). Columns: policies m1 / m2 / m3.
Each line is one branch step k (sequential colour, early = light); y = paired gain in the gap-5 rate vs base.
Writes OUT/value_nk.{png,csv}.
    python scripts/exp26/value_nk_figure.py OUT [second]
With "second", plots the other gap per policy (m1 g6, m2 g7, m3 g8) and writes OUT/value_nk_second.{png,csv}."""

import collections
import csv
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp26"
KS = [0, 1, 2, 3, 4, 5, 6, 7]
COLORS = plt.get_cmap("viridis_r")(np.linspace(0.15, 0.95, len(KS)))


def table(run_dir):
    rows = collections.defaultdict(dict)
    for r in csv.DictReader(open(f"{run_dir}/episodes.csv")):
        rows[r["condition"]].setdefault(r["episode"], r)
    base = rows["base"]
    out = []
    for c, eps in rows.items():
        if m := re.fullmatch(r"b(\d):(\d+)", c):
            keys = [e for e in eps if e in base]
            out.append(dict(k=int(m[1]), N=int(m[2]), n=len(keys),
                            gain=float(np.mean([int(eps[e]["target_mode"]) - int(base[e]["target_mode"]) for e in keys])),
                            collision=float(np.mean([int(eps[e]["collided"]) for e in keys]))))
    return out


def main():
    out = sys.argv[1]
    second = sys.argv[2:] == ["second"]
    cells = {1: "m1_g6", 2: "m2_g7", 3: "m3_g8"} if second else {p: f"m{p}" for p in (1, 2, 3)}
    gaps = {1: 6, 2: 7, 3: 8} if second else {p: 5 for p in (1, 2, 3)}
    name = "value_nk_second" if second else "value_nk"
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), sharex=True, sharey=True)
    rows_out = []
    for i, q in enumerate((0, 6)):
        for j, pol in enumerate((1, 2, 3)):
            ax = axes[i, j]
            pts = table(f"{S}/{cells[pol]}/q{q}/select")
            rows_out += [dict(policy=f"m{pol}", gap=gaps[pol], critic=f"DSRL k{q}", **p) for p in pts]
            for k, color in zip(KS, COLORS):
                line = sorted((p["N"], p["gain"]) for p in pts if p["k"] == k)
                if line:
                    ax.plot(*zip(*line), color=color, linewidth=2, marker="o", markersize=3.5, label=f"k{k}")
            ax.axhline(0, color="#999999", linewidth=0.8)
            ax.set_xscale("log", base=2)
            ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
            ax.minorticks_off()
            ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
            ax.tick_params(labelsize=8, length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            ax.set_title(f"m{pol} gap {gaps[pol]}, critic from DSRL at k{q}", fontsize=8.5, loc="left")
            if i == 1:
                ax.set_xlabel("candidates N", fontsize=8)
            if j == 0:
                ax.set_ylabel("gain in target-gap rate vs base", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=len(KS), loc="lower center",
               bbox_to_anchor=(0.5, -0.09), title="branch step (0 = noisiest)", title_fontsize=8)
    note = " (except the m2 gap 7 ceiling cell)" if second else ""
    fig.suptitle(f"Select with a learned value E = -Q(s, a): k0 peaks and then falls as N grows{note}; the critic "
                 "trained on narrower data (k6) is exploited sooner on m1 / m3", fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"{name}.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, f"{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)


if __name__ == "__main__":
    main()
