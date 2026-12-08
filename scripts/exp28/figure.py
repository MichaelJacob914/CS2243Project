"""exp27 / exp28 figure: select gain vs N per branch step k, hand-written energy vs base-policy critic.

Top row: robomimic square / can / transport, attractor (exp23); bottom row: the success critic (exp28, beta 0).
Second figure: the six Avoid cells with the Monte-Carlo critic (exp27, beta 0). Reads figures/exp28/exp28_<task>.csv
and figures/exp27/exp27.csv (written by the summary scripts). Writes OUT/robomimic_critic.png and OUT/avoid_mc_critic.png.
    python scripts/exp28/figure.py OUT"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def lines(ax, pts, ks):
    colors = plt.get_cmap("viridis_r")(np.linspace(0.15, 0.95, len(ks)))
    for k, c in zip(ks, colors):
        line = sorted((p["N"], p["gain"]) for p in pts if p["k"] == k)
        if line:
            ax.plot(*zip(*line), color=c, linewidth=2, marker="o", markersize=3.5, label=f"k{k}")
    ax.axhline(0, color="#999999", linewidth=0.8)
    ax.set_xscale("log", base=2)
    ax.grid(alpha=0.25, linewidth=0.6)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharey=True)
    for j, t in enumerate(("square", "can", "transport")):
        rows = [dict(r, k=int(r["k"]), N=int(r["N"]), gain=float(r["gain"])) for r in
                csv.DictReader(open(f"figures/exp28/exp28_{t}.csv"))]
        ks = sorted({r["k"] for r in rows})
        for i, energy in enumerate(("attractor", "critic b0")):
            ax = axes[i, j]
            lines(ax, [r for r in rows if r["energy"] == energy], ks)
            ax.set_title(f"{t}: {'hand-written attractor' if i == 0 else 'base-policy success critic'}", fontsize=10)
            if i == 1:
                ax.set_xlabel("candidates N")
        axes[1, j].legend(fontsize=7, ncol=2, frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("success gain vs base")
    fig.suptitle("robomimic select: replacing the attractor with a critic of the frozen policy (no RL)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "robomimic_critic.png"), dpi=150)

    rows = [dict(r, k=int(r["k"]), N=int(r["N"]), gain=float(r["gain"])) for r in
            csv.DictReader(open("figures/exp27/exp27.csv")) if r["beta"] == "0"]
    cells = list(dict.fromkeys(r["cell"] for r in rows))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), sharex=True, sharey=True)
    for ax, cell in zip(axes.flat, cells):
        lines(ax, [r for r in rows if r["cell"] == cell], list(range(8)))
        ax.set_title(cell.replace("_g", " gap "), fontsize=10)
    axes[0, 0].legend(fontsize=7, ncol=2, frameon=False)
    for ax in axes[1]:
        ax.set_xlabel("candidates N")
    for ax in axes[:, 0]:
        ax.set_ylabel("target-gap gain vs base")
    fig.suptitle("D3IL Avoid select with a Monte-Carlo critic of the frozen policy (no RL)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "avoid_mc_critic.png"), dpi=150)


if __name__ == "__main__":
    main()
