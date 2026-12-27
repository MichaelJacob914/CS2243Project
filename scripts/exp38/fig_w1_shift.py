"""exp38 paper figure (W1): the steering window is a noise level, not a position along the chain.

Ten panels, five RoboCasa tasks x two readings of the same two probes (pi0.5, 30 states each, identical states
on both grids):
  top row    control authority O(k) against the NOISE LEVEL t at which the noise enters;
  bottom row the same curves against the CHAIN FRACTION k / K.
Two curves per panel: the policy's own uniform sampler grid, and a shifted grid (t = su/(1+(s-1)u), s = 3). If the
window is a noise level the top row collapses and the bottom row does not; a chain-fraction window predicts the
reverse. Dotted markers at O = 0.5 are the crossings tabulated in tab:vla_noise_schedule.
Writes report/paper/Figures/michael_figures/24_w1_noise_schedule.{pdf,png}.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from factor_summary import ROOT as ROOT_DATA, crossing, load, times  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "report/paper/Figures/michael_figures/24_w1_noise_schedule")
TASKS = [("PickPlaceToasterToCounter", "toaster"), ("CoffeeSetupMug", "coffee"), ("OpenStandMixerHead", "mixer"),
         ("TurnOnElectricKettle", "kettle"), ("PickPlaceCounterToStove", "stove")]
K, SHIFT = 10, 3.0
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#191919", "#cccccc"


def curve(path, states=None):
    v = {s: ks for s, ks in load(path, "vz").items() if len(ks) == K}
    st = sorted(set(v) & set(states)) if states else sorted(v)
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return st, [mean([mean(v[s][k]) / mean(v[s][0]) for s in st]) for k in range(K)]


def main():
    t1, t3 = times(K, 1.0), times(K, SHIFT)
    fr = [k / K for k in range(K)]
    fig, axes = plt.subplots(2, len(TASKS), figsize=(13.2, 5.6), sharey=True)
    for j, (task, short) in enumerate(TASKS):
        s1, _ = curve(os.path.join(ROOT_DATA, f"authority_{task}", "authority.csv"))
        s3, _ = curve(os.path.join(ROOT_DATA, f"authority_shift3_{task}", "authority.csv"))
        common = sorted(set(s1) & set(s3))
        _, o1 = curve(os.path.join(ROOT_DATA, f"authority_{task}", "authority.csv"), common)
        _, o3 = curve(os.path.join(ROOT_DATA, f"authority_shift3_{task}", "authority.csv"), common)
        for i, (xs1, xs3, xlabel) in enumerate([(t1, t3, "noise level $t$ at injection"),
                                                (fr, fr, "chain fraction $k/K$")]):
            ax = axes[i, j]
            ax.axhline(.5, color=GRID, lw=1, zorder=0)
            ax.plot(xs1, o1, "-o", color=BLUE, ms=3.5, lw=1.6, label="own grid")
            ax.plot(xs3, o3, "-o", color=ORANGE, ms=3.5, lw=1.6, label="shifted grid")
            for xs, o, c in ((xs1, o1, BLUE), (xs3, o3, ORANGE)):
                x = crossing(xs, o)
                if x == x:
                    ax.plot([x], [.5], marker="|", ms=9, mew=2, color=c)
            ax.set_xlim(1.02, -0.02) if i == 0 else ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.03, 1.35)
            ax.tick_params(labelsize=8, colors=INK)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(short, fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel("authority $O(k)$", fontsize=9, color=INK)
            ax.set_xlabel(xlabel, fontsize=8, color=INK)
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout(rect=(0, 0, 1, .945))
    fig.subplots_adjust(hspace=.78)
    # Row banners placed from the laid-out axes, so neither can land on the row above's x label.
    for row, (msg, color) in enumerate([("read in noise: the two grids agree", BLUE),
                                        ("read in chain fraction: they do not", ORANGE)]):
        fig.text(.005, axes[row, 0].get_position().y1 + .035, msg, fontsize=9, color=color, weight="bold")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=200)
    print("wrote", OUT + ".pdf")


if __name__ == "__main__":
    main()
