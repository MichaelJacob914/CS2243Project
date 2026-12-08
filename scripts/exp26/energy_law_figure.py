"""exp26 summary figure: the N x k law under three energy types, on the two cells every energy was run on (m2 / m3 gap 5).

Energies: attractor (gap-5 target only), collision-aware (attractor + obstacle barrier, margin .04), learned value
E = -Q(s, a) with the critic of DSRL trained at k0 or at k6. All runs: seed 0, the same 400 episodes, base paired.
Top row: the best branch step at each N. Bottom row: the gain of the noisiest step k0 (how far the energy's tail is
exploited). Writes OUT/energy_law.{png,csv}.
    python scripts/exp26/energy_law_figure.py OUT"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))
from value_nk_figure import table  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
NS = [2, 4, 8, 16, 32, 64]
# energy -> policy -> run dirs (N 2-16 and N 32-64 come from separate runs for the hand-written energies)
RUNS = {
    "attractor": {2: [f"{S}/exp21/avoid/m2/m5/select", f"{S}/exp24/largeN/m2/m5_attractor"],
                  3: [f"{S}/exp21/avoid/m3/m5/select", f"{S}/exp24/largeN/m3/m5_attractor"]},
    "collision-aware": {2: [f"{S}/exp24/aligned/m2/m5_margin0.04", f"{S}/exp24/largeN/m2/m5_aligned"],
                        3: [f"{S}/exp24/heldout_obst/m3/m5_margin0.04", f"{S}/exp24/largeN/m3/m5_aligned"]},
    "learned -Q (critic: DSRL k0)": {p: [f"{S}/exp26/m{p}/q0/select"] for p in (2, 3)},
    "learned -Q (critic: DSRL k6)": {p: [f"{S}/exp26/m{p}/q6/select"] for p in (2, 3)},
}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # reference categorical slots 1-4, fixed order


def points(dirs):
    pts = [p for d in dirs for p in table(d)]
    best = {n: max((p for p in pts if p["N"] == n), key=lambda p: p["gain"]) for n in NS}
    k0 = {n: next(p for p in pts if p["N"] == n and p["k"] == 0) for n in NS}
    return best, k0


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.8), sharex=True)
    rows_out = []
    for j, pol in enumerate((2, 3)):
        for (energy, runs), color in zip(RUNS.items(), COLORS):
            best, k0 = points(runs[pol])
            for n in NS:
                rows_out.append(dict(policy=f"m{pol}", energy=energy, N=n, best_k=best[n]["k"],
                                     best_gain=round(best[n]["gain"], 4), k0_gain=round(k0[n]["gain"], 4),
                                     k0_collision=round(k0[n]["collision"], 4)))
            style = dict(color=color, linewidth=2, marker="o", markersize=4.5, label=energy)
            axes[0, j].plot(NS, [best[n]["k"] for n in NS], **style)
            axes[1, j].plot(NS, [k0[n]["gain"] for n in NS], **style)
        axes[0, j].set_title(f"m{pol} gap 5", fontsize=9, loc="left")
    for ax in axes.flat:
        ax.set_xscale("log", base=2)
        ax.set_xticks(NS, [str(n) for n in NS])
        ax.minorticks_off()
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.tick_params(labelsize=8, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axes[0]:
        ax.set_ylim(-0.4, 7.4)
        ax.set_yticks(range(8))
    for ax in axes[1]:
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.set_xlabel("candidates N", fontsize=8)
    axes[0, 0].set_ylabel("best branch step k\n(0 = noisiest)", fontsize=8)
    axes[1, 0].set_ylabel("gain of k0 vs base", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, frameon=False, ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Under every energy the gain of k0 peaks and then falls as N grows; the more exploitable the energy, the sooner",
                 fontsize=9, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "energy_law.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, "energy_law.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        w.writeheader()
        w.writerows(rows_out)


if __name__ == "__main__":
    main()
