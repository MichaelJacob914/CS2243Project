"""exp19 grid summary: single-step vs multi-step test-time guidance of pi0.5 across suites and energies.

Reads $PI05/exp19/grid/<suite>/<energy>/l*/{calib.json, timing.json, episodes.csv} (pi05_pipeline.py). Per (suite,
energy): base success, and per (setting, target) the paired success difference vs base (same task, init state and
x_T; se over episodes), episode-mean action change (disp), E/E0 on active chunks, the calibrated lambda and the
sampler time overhead vs base. Writes grid_table.csv and two figures in OUT_DIR:
  grid_success.png  paired gain vs step setting, one panel per (suite, energy), both targets;
  grid_lambda.png   calibrated lambda vs guided step (strength needed at matched action change), all panels.
Usage: python scripts/exp19/grid_summary.py GRID_DIR OUT_DIR"""

import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ORDER = ["k0", "k2", "k4", "k6", "k7", "k8", "k9", "k8-9", "k7-9", "k5-9", "k0-4", "all"]


def load(combo_dir):
    rows, calib, timing, seen = defaultdict(dict), {}, {}, set()
    for d in sorted(glob.glob(os.path.join(combo_dir, "l*"))):
        for name, store in (("calib.json", calib), ("timing.json", timing)):
            p = os.path.join(d, name)
            if os.path.exists(p):
                store.update(json.load(open(p)))
        p = os.path.join(d, "episodes.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p)):
                key = (r["condition"], r["task"], r["init"])
                if key not in seen:
                    seen.add(key)
                    rows[r["condition"]][(r["task"], r["init"])] = r
    return rows, calib, timing


def combo_table(rows, calib, timing):
    base = rows.get("base", {})
    out = []
    for setting, by_t in calib.items():
        for t, c in by_t.items():
            cond = f"{setting}:{c['lam']:g}"
            v = rows.get(cond, {})
            keys = [k for k in v if k in base]
            if not keys:
                continue
            d = np.array([int(v[k]["success"]) - int(base[k]["success"]) for k in keys], float)
            f = lambda key: float(np.nanmean([float(v[k][key]) for k in keys]))  # noqa: E731
            eg, eu = f("energy_guided"), f("energy_unguided")
            out.append(dict(setting=setting, target=float(t), lam=c["lam"], n=len(keys),
                            success=float(np.mean([int(v[k]["success"]) for k in keys])),
                            base=float(np.mean([int(base[k]["success"]) for k in keys])),
                            gain=float(d.mean()), se=float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else np.nan,
                            disp=f("disp"), energy_ratio=eg / eu if eu > 0 else np.nan,
                            calib_efficiency=c["efficiency"],
                            time_overhead=timing.get(setting, np.nan) / timing["base"] - 1 if "base" in timing
                            else np.nan))
    return out


def main():
    grid, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    combos = sorted(glob.glob(os.path.join(grid, "*", "*")))
    table, panels = [], []
    for cd in combos:
        suite, energy = cd.split(os.sep)[-2:]
        rows, calib, timing = load(cd)
        if "base" not in rows:
            continue
        tab = combo_table(rows, calib, timing)
        base = rows["base"]
        print(f"\n== {suite} / {energy}: base {np.mean([int(r['success']) for r in base.values()]):.3f} "
              f"({len(base)} eps)")
        print(f"{'setting':>7} {'tgt':>4} {'lambda':>9} {'n':>4} {'gain':>7} {'se':>6} {'disp':>6} {'E/E0':>6} "
              f"{'eff':>5} {'time+':>6}")
        for r in sorted(tab, key=lambda r: (r["target"], ORDER.index(r["setting"]) if r["setting"] in ORDER else 99)):
            print(f"{r['setting']:>7} {r['target']:>4.2f} {r['lam']:>9.4g} {r['n']:>4} {r['gain']:>+7.3f} "
                  f"{r['se']:>6.3f} {r['disp']:>6.3f} {r['energy_ratio']:>6.3f} {r['calib_efficiency']:>5.2f} "
                  f"{r['time_overhead']:>+6.0%}")
        for r in tab:
            table.append(dict(suite=suite, energy=energy, **r))
        panels.append((suite, energy, tab, calib))
    if not table:
        print("no finished conditions yet")
        return
    with open(os.path.join(out_dir, "grid_table.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    n = len(panels)
    cols = min(5, n)
    rws = -(-n // cols)
    fig, axes = plt.subplots(rws, cols, figsize=(3.6 * cols, 2.8 * rws), sharey=True, squeeze=False)
    for ax, (suite, energy, tab, _) in zip(axes.flat, panels):
        for t, col, dx in ((0.15, "#4a7bb7", -0.12), (0.3, "#c2552d", 0.12)):
            pts = [r for r in tab if r["target"] == t and r["setting"] in ORDER]
            x = [ORDER.index(r["setting"]) + dx for r in pts]
            ax.errorbar(x, [r["gain"] for r in pts], yerr=[r["se"] for r in pts], fmt="o", ms=3.5, lw=1, color=col,
                        label=f"action change {t}")
        ax.axhline(0, color="0.4", lw=0.8, ls=":")
        ax.axvline(6.5, color="0.85", lw=0.8)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels(ORDER, rotation=70, fontsize=6.5)
        ax.set_title(f"{suite.replace('libero_object_', '')} / {energy}", fontsize=8.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=6.5, frameon=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("success gain vs base", fontsize=8)
    fig.suptitle("Test-time guidance of pi0.5: paired success gain per guided step set (left of the line: one step)",
                 fontsize=9.5)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "grid_success.png"), dpi=140)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    singles = [s for s in ORDER if "-" not in s and s != "all"]
    for suite, energy, _, calib in panels:
        ks = [int(s[1:]) for s in singles if s in calib]
        lam = [calib[s]["0.15"]["lam"] for s in singles if s in calib]
        ax.plot(ks, lam, color="0.55", lw=0.8, alpha=0.7)
    ax.set_yscale("log")
    ax.set_xlabel("guided flow step k (0 = noise, 9 = last)")
    ax.set_ylabel("lambda for first-chunk action change 0.15")
    ax.set_title("Strength needed per step (one line per suite x energy)", fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "grid_lambda.png"), dpi=140)
    print("saved", out_dir)


if __name__ == "__main__":
    main()
