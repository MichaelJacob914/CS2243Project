"""exp24 figure: gain vs compute for the steering families on D3IL Avoid cells.

Every condition in a panel's run directories is one point (paired gain in the target-gap rate vs base, by episode id);
each family's line is its Pareto frontier (best gain at no more compute). Compute is network evaluations per action
chunk (NFE), counted ideally: DDIM K = 8 steps; a candidate re-noised at step k shares the first k evaluations and adds
8 - k; a gradient step adds one backward pass, counted as 2 evaluations.
    base 8 | select b<k>:<N> 8 + (N-1)(8-k) | iterated s<k1>-<k2>..:<n> 8 + sum_s (n-1)(8-k_s)
    gradient k<j> 10, k<a>-<b> 8 + 2(b-a+1), all 24 | hybrid h<k>x<n>@k7 = select b<k>:<n> + 3 (re-run the last step)
Measured wall-clock per chunk is in the CSV too (CPU, batched candidates, so it under-counts select's cost).
Writes OUT/cost_gain.{png,csv}.
    python scripts/exp24/cost_gain_figure.py OUT"""

import collections
import csv
import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
K = 8
PANELS = [  # (title, run-dir globs; first (condition, episode) occurrence wins)
    ("m1 gap 6, attractor energy", [f"{S}/exp21/avoid/m6/*", f"{S}/exp24/largeN/m1/m6_attractor"]),
    ("m2 gap 8, attractor energy", [f"{S}/exp24/heldout/m2/m8/*"]),
    ("m3 gap 5, attractor energy", [f"{S}/exp21/avoid/m3/m5/*", f"{S}/exp24/largeN/m3/m5_attractor"]),
    ("m3 gap 5, collision-aware energy", [f"{S}/exp24/heldout_obst/m3/m5_margin0.04", f"{S}/exp24/grad_aligned/m3/m5",
                                          f"{S}/exp24/grad_aligned/m3/m5/hybrid",
                                          f"{S}/exp24/largeN/m3/m5_aligned"]),
]
FAMILIES = {"select": "#257de0", "iterated select": "#f47230", "gradient": "#00b894", "select + k7 gradient": "#6a4ce2"}


def family_and_cost(cond):
    """(family, NFE per chunk) of a condition name, or None for base / other rows."""
    name = cond.split(":")[0]
    if m := re.fullmatch(r"b(\d+):(\d+)", cond):
        return "select", K + (int(m[2]) - 1) * (K - int(m[1]))
    if m := re.fullmatch(r"s([\d-]+):(\d+)", cond):
        return "iterated select", K + sum((int(m[2]) - 1) * (K - int(k)) for k in m[1].split("-"))
    if m := re.fullmatch(r"h(\d+)x(\d+)@k7", name):
        return "select + k7 gradient", K + (int(m[2]) - 1) * (K - int(m[1])) + 3
    if name == "all":
        return "gradient", K + 2 * K
    if m := re.fullmatch(r"k(\d+)(?:-(\d+))?", name):
        return "gradient", K + 2 * (int(m[2] or m[1]) - int(m[1]) + 1)
    return None


def load(globs):
    rows, timing = collections.defaultdict(dict), {}
    for d in sorted(d for g in globs for d in glob.glob(g) if os.path.exists(f"{d}/episodes.csv")):
        for r in csv.DictReader(open(f"{d}/episodes.csv")):
            rows[r["condition"]].setdefault(r["episode"], r)
        if os.path.exists(f"{d}/timing.json"):
            for c, t in json.load(open(f"{d}/timing.json")).items():
                timing.setdefault(c, t)
    base = rows["base"]
    points = []
    for cond, eps in rows.items():
        fc = family_and_cost(cond)
        if fc is None:
            continue
        keys = [e for e in eps if e in base]
        points.append(dict(condition=cond, family=fc[0], nfe=fc[1], n=len(keys),
                           gain=np.mean([int(eps[e]["target_mode"]) - int(base[e]["target_mode"]) for e in keys]),
                           collision=np.mean([int(eps[e]["collided"]) for e in keys]),
                           wall_x_base=timing.get(cond, np.nan) / timing.get("base", np.nan)))
    return points


def frontier(pts):
    """Pareto frontier: points sorted by NFE whose gain beats every cheaper point."""
    out, best = [], -np.inf
    for p in sorted(pts, key=lambda p: (p["nfe"], -p["gain"])):
        if p["gain"] > best:
            out.append(p)
            best = p["gain"]
    return out


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.4 * len(PANELS), 3.3), sharey=True)
    table = []
    for ax, (title, globs) in zip(axes, PANELS):
        points = load(globs)
        for fam, color in FAMILIES.items():
            pts = [p for p in points if p["family"] == fam]
            if not pts:
                continue
            ax.scatter([p["nfe"] for p in pts], [p["gain"] for p in pts], s=9, color=color, alpha=0.3, linewidths=0)
            f = frontier(pts)
            ax.step([p["nfe"] for p in f], [p["gain"] for p in f], where="post", color=color, linewidth=2, label=fam)
            ax.scatter([p["nfe"] for p in f], [p["gain"] for p in f], s=22, color=color, edgecolors="white",
                       linewidths=1, zorder=3)
            best = f[-1]
            ax.annotate(best["condition"].split(":")[0] if fam == "gradient" else best["condition"],
                        (best["nfe"], best["gain"]), xytext=(3, -10 if fam == "select" else 4), textcoords="offset points", fontsize=6.5,
                        color="#333333")
        table += [dict(panel=title, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in p.items()})
                  for p in points]
        ax.set_xscale("log")
        ax.set_xticks([8, 16, 32, 64, 128, 256], ["8", "16", "32", "64", "128", "256"])
        ax.minorticks_off()
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
        ax.set_title(title, fontsize=8.5, loc="left")
        ax.set_xlabel("network evaluations per chunk (base = 8)", fontsize=8)
        ax.tick_params(labelsize=8, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[0].set_ylabel("gain in target-gap rate vs base", fontsize=8)
    handles = [plt.Line2D([], [], color=c, linewidth=2, marker="o", markeredgecolor="white") for c in FAMILIES.values()]
    fig.legend(handles, list(FAMILIES), fontsize=8, frameon=False, ncol=len(FAMILIES), loc="lower center",
               bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Compute vs gain: one late gradient step (+2 evaluations) is the cheapest gain; select passes it only "
                 "with a collision-aware energy and >= 64 evaluations per chunk", fontsize=9, x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "cost_gain.png"), dpi=170, bbox_inches="tight")
    with open(os.path.join(out, "cost_gain.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    for title, globs in PANELS:
        pts = load(globs)
        print(title)
        for fam in FAMILIES:
            f = frontier([p for p in pts if p["family"] == fam])
            if f:
                print(f"  {fam:>22}: " + "  ".join(f"{p['condition']} {p['nfe']}:{p['gain']:+.2f}" for p in f))


if __name__ == "__main__":
    main()
