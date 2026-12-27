"""A9: method-specific timing on the exp32 standard image benchmarks (stdlib only).

For each (model, task) in figures/exp32/<cell>/summary.csv (gains paired over the unsteered sample, n = 100):
  - best-of-8 gain at k0 and the step where it first falls below half of that (linear interpolation);
  - single-step guidance (guide1) at relative strength .15: gain at k0 and the best step with its gain;
  - mix (best-of-8 at k0, then guide1 .15 at a late step k): best over k in {8, 12, 16}, against its two components
    at matched compute (best-of-9 at k0) and guide1 .15 at the same k.
Gain = the trained reward (t2i: r_<task>) or PSNR (inverse problems).
"""
import csv

CELLS = ["dit_t2i", "sd35_t2i", "adm_inverse", "admu_inverse"]


def load(cell):
    with open(f"figures/exp32/{cell}/summary.csv") as f:
        return list(csv.DictReader(f))


def gain(row):
    key = "psnr" if row.get("psnr") not in (None, "") else "r_" + row["task"]
    return float(row[key])


for cell in CELLS:
    rows = load(cell)
    for task in sorted({r["task"] for r in rows}):
        R = {(r["method"], r["cond"]): r for r in rows if r["task"] == task}
        g = lambda m, c: gain(R[(m, c)]) if (m, c) in R else None
        bon = sorted((int(c.split("_")[0][1:]), gain(r)) for (m, c), r in R.items() if m == "bon" and c.endswith("_n8"))
        b0 = bon[0][1]
        half = None
        for (k0, v0), (k1, v1) in zip(bon, bon[1:]):
            if v0 >= b0 / 2 > v1:
                half = k0 + (k1 - k0) * (v0 - b0 / 2) / (v0 - v1)
                break
        g1 = sorted((int(c.split("_")[0][1:]), gain(r)) for (m, c), r in R.items() if m == "guide1" and c.endswith("_l0.15"))
        kbest, vbest = max(g1, key=lambda t: t[1])
        mixes = [(k, g("mix", f"k0_k{k}_l0.15"), g("guide1", f"k{k}_l0.15")) for k in (8, 12, 16)]
        km, vm, vg = max(mixes, key=lambda t: t[1])
        b9 = g("bon", "k0_n9")
        print(f"{cell:13s} {task:9s} bon8 k0 {b0:+.3f} half@k{half:.1f} | guide1.15 k0 {g1[0][1]:+.3f} "
              f"best k{kbest} {vbest:+.3f} | mix k0+k{km} {vm:+.3f} vs bon9 {b9:+.3f} / guide1 k{km} {vg:+.3f}")
