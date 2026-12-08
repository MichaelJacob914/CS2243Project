"""exp27 summary: select with the base-policy Monte-Carlo critic (beta 0 / 1) vs the DSRL critics of exp26, on the six
Avoid cells. Prints per cell the gain table (k rows x N columns, paired target-gap gain vs base, 400 eps) for beta 0,
then the four pre-registered prediction checks of exp_27_base_critic_2026-12-07.md. Writes OUT/exp27.csv.
    python scripts/exp27/summary.py OUT"""

import csv
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp26"))
from value_nk_figure import table  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
CELLS = {"m1_g5": "m1", "m2_g5": "m2", "m3_g5": "m3", "m1_g6": "m1_g6", "m2_g7": "m2_g7", "m3_g8": "m3_g8"}


def grid(run_dir):
    return {(p["k"], p["N"]): p for p in table(run_dir)}


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    rows, checks = [], {i: [] for i in (1, 2, 3, 4)}
    for cell, e26 in CELLS.items():
        mc = {b: grid(f"{S}/exp27/{cell}/b{b}/select") for b in (0, 1)}
        dsrl = {q: grid(f"{S}/exp26/{e26}/q{q}/select") for q in (0, 6)}
        g0 = mc[0]
        Ns = sorted({n for _, n in g0})
        print(f"\n## {cell}: MC critic beta 0 (gain vs base)\n k " + "".join(f"{'N' + str(n):>8}" for n in Ns))
        for k in range(8):
            print(f"k{k}" + "".join(f"{g0[k, n]['gain']:+8.3f}" if (k, n) in g0 else " " * 8 for n in Ns))
        best = lambda g: max(g.values(), key=lambda p: p["gain"])  # noqa: E731
        bk = lambda g, n: max((k for k in range(8) if (k, n) in g), key=lambda k: g[k, n]["gain"])  # noqa: E731
        k0 = [g0[0, n]["gain"] for n in Ns]
        c1 = k0[-1] < max(k0) and bk(g0, 64) > bk(g0, 2)
        b_mc, b_ds = best(g0), max(best(dsrl[0]), best(dsrl[6]), key=lambda p: p["gain"])
        c2 = b_mc["gain"] >= b_ds["gain"] - 0.10
        c3 = g0[0, 64]["gain"] <= dsrl[0][0, 64]["gain"]
        c4 = mc[1][0, 64]["gain"] > g0[0, 64]["gain"] and abs(best(mc[1])["gain"] - b_mc["gain"]) <= 0.05
        for i, c in zip((1, 2, 3, 4), (c1, c2, c3, c4)):
            checks[i].append(c)
        print(f"best MC b0 k{b_mc['k']} N{b_mc['N']} {b_mc['gain']:+.3f} | best MC b1 {best(mc[1])['gain']:+.3f} | "
              f"best DSRL critic k{b_ds['k']} N{b_ds['N']} {b_ds['gain']:+.3f}")
        print(f"k0 by N: " + " ".join(f"{x:+.2f}" for x in k0) + f" | best k at N2 / N64: {bk(g0, 2)} / {bk(g0, 64)}"
              f" | k0@N64 MC b0 {g0[0, 64]['gain']:+.3f}, b1 {mc[1][0, 64]['gain']:+.3f}, DSRL-k0 critic "
              f"{dsrl[0][0, 64]['gain']:+.3f} | collisions at best {b_mc['collision']:.3f}")
        print(f"checks: P1 law {c1}, P2 within .10 of DSRL {c2}, P3 k0@64 <= DSRL {c3}, P4 pessimism {c4}")
        for b in (0, 1):
            rows += [dict(cell=cell, beta=b, **p) for p in table(f"{S}/exp27/{cell}/b{b}/select")]
    print("\n## prediction tally: " + ", ".join(f"P{i} {sum(v)}/{len(v)}" for i, v in checks.items()))
    with open(os.path.join(out, "exp27.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
