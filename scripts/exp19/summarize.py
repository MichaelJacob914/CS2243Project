"""exp19 summary: success of single-step guidance vs the step k and the strength, LIBERO-PRO object x0.3.

Reads every episodes.csv under the sweep directory (one per GPU). Per condition: success (mean, binomial SE), mean
executed-action change vs the unguided chunk from the same noise (disp, env units), guided / unguided energy ratio on
active chunks. Figure: success vs disp, one curve per k (k0 black, viridis for k1..k9, gray dashed = every step),
dotted = base; success vs lambda.
Usage: python scripts/exp19/summarize.py SWEEP_DIR OUT.png"""

import csv
import glob
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def load(sweep):
    """Rows per condition. Two jobs may run the same condition from opposite ends of a list (g<i> and g<i>r); an
    episode (condition, task, init) is counted once, from the first file in sorted order."""
    rows, seen = defaultdict(list), set()
    for f in sorted(glob.glob(os.path.join(sweep, "*", "episodes.csv"))):
        for r in csv.DictReader(open(f)):
            key = (r["condition"], r["task"], r["init"])
            if key not in seen:
                seen.add(key)
                rows[r["condition"]].append(r)
    return rows


def stats(rs):
    s = np.array([int(r["success"]) for r in rs], float)
    f = lambda key: float(np.nanmean([float(r[key]) for r in rs]))  # noqa: E731
    eg, eu = f("energy_guided"), f("energy_unguided")
    return dict(n=len(s), success=s.mean(), se=s.std(ddof=1) / np.sqrt(len(s)) if len(s) > 1 else np.nan,
                disp=f("disp"), energy_ratio=eg / eu if eu > 0 else np.nan,
                lifted=float(np.mean([int(r["lifted"]) for r in rs])))


def split(cond):
    if cond == "base":
        return "base", 0.0
    steps, lam = cond.split(":")
    return steps, float(lam)


def colour(steps):
    if steps == "all":
        return "0.5"
    k = int(steps[1:])
    return "black" if k == 0 else plt.cm.viridis(0.08 + 0.84 * (k - 1) / 8)


def main():
    sweep, out = sys.argv[1], sys.argv[2]
    table = {c: stats(rs) for c, rs in load(sweep).items()}
    base = table.get("base")
    print(f"{'condition':>10} {'n':>4} {'success':>8} {'se':>6} {'lifted':>7} {'disp':>7} {'E/E0':>6}")
    for c in sorted(table, key=lambda c: (split(c)[0] != "base", split(c)[0] == "all", split(c)[0], split(c)[1])):
        t = table[c]
        print(f"{c:>10} {t['n']:>4} {t['success']:>8.3f} {t['se']:>6.3f} {t['lifted']:>7.3f} {t['disp']:>7.4f} "
              f"{t['energy_ratio']:>6.3f}")
    curves = defaultdict(list)
    for c, t in table.items():
        steps, lam = split(c)
        if steps != "base":
            curves[steps].append((lam, t))
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for steps in sorted(curves, key=lambda s: (s == "all", int(s[1:]) if s != "all" else 99)):
        pts = sorted(curves[steps], key=lambda p: p[0])
        lam = np.array([p[0] for p in pts])
        succ = np.array([p[1]["success"] for p in pts])
        disp = np.array([p[1]["disp"] for p in pts])
        kw = dict(color=colour(steps), lw=2.4 if steps == "k0" else 1.6, ls="--" if steps == "all" else "-",
                  marker="o", ms=3.5, label=steps if steps == "all" else f"step {steps[1:]}")
        a1.plot(disp, succ, **kw)
        a2.plot(lam, succ, **kw)
    for ax in (a1, a2):
        if base:
            ax.axhline(base["success"], color="0.25", ls=":", lw=1.2, label="base")
        ax.grid(axis="y", color="0.93", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    a1.set_xscale("log")
    a2.set_xscale("log")
    a1.set_xlabel("mean executed-action change vs unguided (env units)")
    a2.set_xlabel("guidance strength lambda")
    a1.set_ylabel("success")
    a2.legend(fontsize=7, frameon=False, ncol=2, loc="best")
    n = base["n"] if base else 0
    fig.suptitle(f"Single-step gradient guidance of pi0.5, LIBERO-PRO object x0.3 (6 tasks, {n} episodes per point)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
