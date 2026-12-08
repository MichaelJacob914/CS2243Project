"""exp21 figure: on D3IL Avoid, the best single step for branch-and-select moves later as the number of candidates N
grows. One heatmap per (policy, target gap): paired gain in the target-gap rate vs base (400 episodes per cell) over
step k (columns, 0 = noisiest) and N (rows); a box marks the best k of each row. Also writes the table as CSV.
    python scripts/exp21/avoid_nk_figure.py OUT_DIR"""

import csv
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp21/avoid"
PANELS = [  # (title, run directories whose episodes.csv pair by episode id)
    ("policy m1, gap 5", [f"{ROOT}/select"] + sorted(glob.glob(f"{ROOT}/m5/select*"))),
    ("policy m1, gap 6", sorted(glob.glob(f"{ROOT}/m6/select*"))),
    ("policy m2, gap 5", [f"{ROOT}/m2/m5/select"]),
    ("policy m3, gap 5", [f"{ROOT}/m3/m5/select"]),
]
# diverging: red (worse than base) - neutral gray - blue (better than base)
CMAP = LinearSegmentedColormap.from_list("gain", ["#ec4647", "#efefef", "#257de0"])


def load(dirs):
    rows = {}
    for d in dirs:
        for r in csv.DictReader(open(os.path.join(d, "episodes.csv"))):
            rows.setdefault(r["condition"], {}).setdefault(r["episode"], int(r["target_mode"]))
    base = rows["base"]
    gain = {}
    for cond, eps in rows.items():
        m = re.fullmatch(r"b(\d+):(\d+)", cond)
        if m:
            keys = [e for e in eps if e in base]
            gain[int(m.group(2)), int(m.group(1))] = np.mean([eps[e] - base[e] for e in keys])
    return gain, np.mean(list(base.values()))


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.3 * len(PANELS), 3.3), sharex=True)
    table = []
    for ax, (title, dirs) in zip(axes, PANELS):
        gain, base = load(dirs)
        ns, ks = sorted({n for n, _ in gain}), sorted({k for _, k in gain})
        grid = np.array([[gain.get((n, k), np.nan) for k in ks] for n in ns])
        im = ax.imshow(grid, cmap=CMAP, vmin=-0.7, vmax=0.7, aspect="auto")
        for i, n in enumerate(ns):
            j = int(np.nanargmax(grid[i]))
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, edgecolor="#222222", linewidth=1.3))
            ax.text(j, i, f"{grid[i, j]:+.2f}".replace("+0.", "+."), ha="center", va="center", fontsize=6.5,
                    color="#111111")
            table += [dict(panel=title, N=n, k=k, gain=round(float(grid[i, jj]), 4), base=round(float(base), 4))
                      for jj, k in enumerate(ks)]
        ax.set_xticks(range(len(ks)), [str(k) for k in ks], fontsize=8)
        ax.set_yticks(range(len(ns)), [str(n) for n in ns], fontsize=8)
        ax.set_xlabel("selection step k (0 = noisiest)", fontsize=8)
        ax.set_title(f"{title} (base {base:.2f})", fontsize=9)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("candidates N", fontsize=8)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    cb.set_label("gain in target-gap rate vs base", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle("Branch-and-select on D3IL Avoid: the best step (boxed) moves later as N grows", fontsize=10)
    fig.savefig(os.path.join(out, "avoid_select_nk.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, "avoid_select_nk.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print("saved", out)


if __name__ == "__main__":
    main()
