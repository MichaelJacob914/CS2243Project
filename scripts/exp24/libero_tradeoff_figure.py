"""exp24 figure: π0.5 libero_10 redirect, the trade-off between lifting the redirect target and still lifting the
instructed object, per guidance step.

One point per (step setting, λ, init set): x = lift-rate gain of the redirect target vs base (paired by task and init),
y = instructed-object lift rate under guidance (base .70). Steps are colour-coded; small / large λ share a colour and
differ in marker. Writes OUT/libero_tradeoff.{png,csv}.
    python scripts/exp24/libero_tradeoff_figure.py OUT"""

import collections
import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/exp24"
INIT_SETS = {"inits 0-9": f"{S}/redirect_libero10", "inits 10-19": f"{S}/redirect_libero10_i10",
             "inits 20-29": f"{S}/redirect_libero10_i20"}
STEPS = {"k2": "#257de0", "k5": "#00b894", "k7": "#f4b400", "k8": "#f47230", "k9": "#d1365a", "all": "#6a4ce2"}


def load(root):
    rows = collections.defaultdict(dict)
    for f in sorted(glob.glob(f"{root}/*/episodes.csv") + glob.glob(f"{root}/episodes.csv")):
        for r in csv.DictReader(open(f)):
            rows[r["condition"]].setdefault((r["task"], r["init"]), r)
    return rows


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    table = []
    for init_set, root in INIT_SETS.items():
        rows = load(root)
        base = rows["base"]
        conds = [c for c in rows if c.split(":")[0] in STEPS]
        for step in STEPS:
            lams = sorted((float(c.split(":")[1]), c) for c in conds if c.split(":")[0] == step)
            for i, (_, c) in enumerate(lams):
                keys = [k for k in rows[c] if k in base]
                gain = np.mean([int(rows[c][k]["lifted"]) - int(base[k]["lifted"]) for k in keys])
                instr = np.mean([int(rows[c][k]["lifted_instr"]) for k in keys])
                table.append(dict(init_set=init_set, condition=c, step=step, lam_rank="small" if i == 0 else "large",
                                  n=len(keys), lift_gain=round(gain, 3), instr_lift=round(instr, 3)))
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.axhline(0.70, color="#999999", linewidth=0.8, linestyle="--")
    ax.text(0.005, 0.71, "base instructed-object lift (.70)", fontsize=7, color="#666666")
    for step, color in STEPS.items():
        for rank, marker in (("small", "o"), ("large", "s")):
            pts = [r for r in table if r["step"] == step and r["lam_rank"] == rank]
            ax.scatter([r["lift_gain"] for r in pts], [r["instr_lift"] for r in pts], s=34, marker=marker,
                       color=color, edgecolors="white", linewidths=1, zorder=3)
    handles = [plt.Line2D([], [], color=c, marker="o", linestyle="", markeredgecolor="white", markersize=7)
               for c in STEPS.values()]
    handles += [plt.Line2D([], [], color="#555555", marker=m, linestyle="", markersize=6) for m in ("o", "s")]
    ax.legend(handles, list(STEPS) + ["small λ", "large λ"], fontsize=7, frameon=False, loc="upper left",
              bbox_to_anchor=(1.0, 1.0))
    ax.set_xlabel("redirect-target lift gain vs base", fontsize=8)
    ax.set_ylabel("instructed-object lift rate under guidance", fontsize=8)
    ax.set_ylim(-0.02, 0.78)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.tick_params(labelsize=8, length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("π0.5 libero_10: early / mid steps redirect while keeping the instruction;\n"
                 "the last step lifts most but drops it (3 init sets, 100 episodes each)", fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "libero_tradeoff.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, "libero_tradeoff.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for r in table:
        print(r)


if __name__ == "__main__":
    main()
