"""exp24 figure: the best branch-and-select step depends on whether the selection energy can be exploited. Rows: the
attractor-only energy (exp21) and the collision-aware energy (obstacle w 100, margin .04); columns: Avoid cells. Each
panel is the paired gain in the target-gap rate vs base over step k (0 = noisiest) and N; a box marks each row's best k.
Writes OUT/aligned_nk.png and OUT/aligned_nk.csv.
    python scripts/exp24/aligned_figure.py OUT"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp21"))
from avoid_nk_figure import CMAP, load  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
CELLS = [  # (title, attractor-only run dirs, aligned run dirs)
    ("policy m2, gap 5", [f"{S}/exp21/avoid/m2/m5/select"], [f"{S}/exp24/aligned/m2/m5_margin0.04"]),
    ("policy m3, gap 5", [f"{S}/exp21/avoid/m3/m5/select"], [f"{S}/exp24/heldout_obst/m3/m5_margin0.04"]),
    ("policy m1, gap 6", [f"{S}/exp21/avoid/m6/select_a", f"{S}/exp21/avoid/m6/select_b",
                          f"{S}/exp21/avoid/m6/select_n3_6", f"{S}/exp21/avoid/m6/select_n12_32"],
     [f"{S}/exp24/aligned/m1/m6_margin0.04"]),
]
NS = [2, 4, 8, 16]


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(2, len(CELLS), figsize=(3.3 * len(CELLS), 5.6), sharex=True)
    table = []
    for j, (title, plain, aligned) in enumerate(CELLS):
        for i, (energy, dirs) in enumerate([("attractor only", plain), ("collision-aware", aligned)]):
            ax = axes[i, j]
            gain, base = load(dirs)
            ks = sorted({k for _, k in gain})
            grid = np.array([[gain.get((n, k), np.nan) for k in ks] for n in NS])
            im = ax.imshow(grid, cmap=CMAP, vmin=-0.75, vmax=0.75, aspect="auto")
            for r, n in enumerate(NS):
                c = int(np.nanargmax(grid[r]))
                ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, edgecolor="#222222", linewidth=1.3))
                ax.text(c, r, f"{grid[r, c]:+.2f}".replace("+0.", "+."), ha="center", va="center", fontsize=6.5)
                table += [dict(cell=title, energy=energy, N=n, k=k, gain=round(float(grid[r, kk]), 4),
                               base=round(float(base), 4)) for kk, k in enumerate(ks)]
            ax.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=8)
            ax.set_yticks(range(len(NS)), [str(n) for n in NS], fontsize=8)
            ax.set_title(f"{title}, {energy}", fontsize=8.5)
            if j == 0:
                ax.set_ylabel("candidates N", fontsize=8)
            if i == 1:
                ax.set_xlabel("selection step k (0 = noisiest)", fontsize=8)
            for sp in ax.spines.values():
                sp.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("gain in target-gap rate vs base", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("With an energy that cannot be exploited by crashing, the best select step moves early and gains "
                 "keep rising with N", fontsize=9.5)
    fig.savefig(os.path.join(out, "aligned_nk.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, "aligned_nk.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("saved", out)


if __name__ == "__main__":
    main()
