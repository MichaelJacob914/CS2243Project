"""Bootstrap confidence intervals for the best-of-8 half-gain fraction (A10 and A11).

The half-gain point is an interpolated statistic of a whole curve, so its sampling error is not the standard error
of any single point. Resample ITEMS with replacement (the gains are paired per item, so the item is the unit),
recompute the per-k mean gain curve and its half-gain point on each resample, and report the percentile interval.
Stdlib only.
"""
import os
import random
import sys
from collections import defaultdict

from bench_tables import E32, bon_k, half_point, read_rows

B = 2000
# group -> label -> (results dir, K, task, metric)
GROUPS = {
    "A11 SD3.5 / PickScore, K=20, by resolution": {
        " 512 px (benchmark run)": (f"{E32}/runs/sd35_t2i", 20, "pickscore", "r_pickscore"),
        " 512 px": (f"{E32}/a11/a11_sd35_pickscore_res512", 20, "pickscore", "r_pickscore"),
        " 768 px": (f"{E32}/a11/a11_sd35_pickscore_res768", 20, "pickscore", "r_pickscore"),
        "1024 px": (f"{E32}/a11/a11_sd35_pickscore_res1024", 20, "pickscore", "r_pickscore"),
    },
    "A16 SD3.5 / PickScore, K=20, 512 px, by timestep shift": {
        "shift 1.0": (f"{E32}/a16/a16_sd35_pickscore_shift1.0", 20, "pickscore", "r_pickscore"),
        "shift 3.0": (f"{E32}/a11/a11_sd35_pickscore_res512", 20, "pickscore", "r_pickscore"),
        "shift 6.0": (f"{E32}/a16/a16_sd35_pickscore_shift6.0", 20, "pickscore", "r_pickscore"),
    },
    "A13 SD3.5 / PickScore, K=20, 512 px, by CFG scale": {
        "CFG 1.0": (f"{E32}/a13/a13_sd35_pickscore_cfg1.0", 20, "pickscore", "r_pickscore"),
        "CFG 4.5": (f"{E32}/a11/a11_sd35_pickscore_res512", 20, "pickscore", "r_pickscore"),
        "CFG 9.0": (f"{E32}/a13/a13_sd35_pickscore_cfg9.0", 20, "pickscore", "r_pickscore"),
    },
    "A10 DiT / PickScore, by step count": {
        "K=10": (f"{E32}/a10/a10_dit_pickscore_K10", 10, "pickscore", "r_pickscore"),
        "K=20": (f"{E32}/runs/dit_t2i", 20, "pickscore", "r_pickscore"),
        "K=50": (f"{E32}/a10/a10_dit_pickscore_K50", 50, "pickscore", "r_pickscore"),
    },
    "A10 ADM / sr4, by step count": {
        "K=10": (f"{E32}/a10/a10_adm_sr4_K10", 10, "sr4", "psnr"),
        "K=20": (f"{E32}/runs/adm_inverse", 20, "sr4", "psnr"),
        "K=50": (f"{E32}/a10/a10_adm_sr4_K50", 50, "sr4", "psnr"),
    },
}


def per_item_gains(d, task, metric):
    """item -> {k: gain of bon-8 at k over that item's own unsteered sample}."""
    rows = read_rows(d, task)
    base = {int(r["item"]): float(r[metric]) for r in rows if r["method"] == "base" and r[metric] not in ("", None)}
    g = defaultdict(dict)
    for r in rows:
        if r["method"] != "bon" or r[metric] in ("", None):
            continue
        k, it = bon_k(r), int(r["item"])
        if k is not None and it in base:
            g[it][k] = float(r[metric]) - base[it]
    return g


def half_of(items, gains):
    curve = defaultdict(list)
    for it in items:
        for k, v in gains[it].items():
            curve[k].append(v)
    return half_point({k: (sum(v) / len(v), len(v), 0.0) for k, v in curve.items()})


# Pairs whose half-gain DIFFERENCE is worth an interval: the cells share items, so resampling the shared items
# once and recomputing both curves on the same draw removes the item variance the two cells have in common.
PAIRED = {
    "A11 SD3.5 / PickScore, K=20, by resolution": [(" 768 px", "1024 px"), (" 512 px", "1024 px"),
                                                   (" 512 px", " 768 px")],
    "A16 SD3.5 / PickScore, K=20, 512 px, by timestep shift": [("shift 1.0", "shift 6.0"),
                                                               ("shift 1.0", "shift 3.0"),
                                                               ("shift 3.0", "shift 6.0")],
    "A13 SD3.5 / PickScore, K=20, 512 px, by CFG scale": [("CFG 1.0", "CFG 9.0"), ("CFG 4.5", "CFG 9.0"),
                                                          ("CFG 1.0", "CFG 4.5")],
    "A10 DiT / PickScore, by step count": [("K=10", "K=50")],
    "A10 ADM / sr4, by step count": [("K=10", "K=50")],
}


def paired_diff(rng, cells, a, b):
    """95 % interval for half_gain(a) - half_gain(b) as chain fractions, over the items both cells scored."""
    (da, Ka, ta, ma), (db, Kb, tb, mb) = cells[a], cells[b]
    ga, gb = per_item_gains(da, ta, ma), per_item_gains(db, tb, mb)
    items = sorted(set(ga) & set(gb))
    point = half_of(items, ga) / Ka - half_of(items, gb) / Kb
    draws = []
    for _ in range(B):
        draw = [rng.choice(items) for _ in items]
        ha, hb = half_of(draw, ga), half_of(draw, gb)
        if ha is not None and hb is not None:
            draws.append(ha / Ka - hb / Kb)
    draws.sort()
    return point, len(items), draws[int(.025 * len(draws))], draws[int(.975 * len(draws))], len(draws)


def main():
    rng = random.Random(0)
    print(f"best-of-8 half-gain point as a chain fraction, {B} item bootstraps (items resampled with replacement)")
    for group, cells in GROUPS.items():
        print(f"\n== {group}")
        for label, (d, K, task, metric) in cells.items():
            if not os.path.isdir(d):
                print(f"{label}  (missing {d})")
                continue
            gains = per_item_gains(d, task, metric)
            items = sorted(gains)
            point = half_of(items, gains)
            draws = []
            for _ in range(B):
                h = half_of([rng.choice(items) for _ in items], gains)
                if h is not None:
                    draws.append(h / K)
            draws.sort()
            lo, hi = draws[int(.025 * len(draws))], draws[int(.975 * len(draws))]
            print(f"{label}  n={len(items):>3}  half-gain f = {point / K:.3f}  95% CI [{lo:.3f}, {hi:.3f}]"
                  f"   ({len(draws)}/{B} resamples had a crossing)")
        for a, b in PAIRED.get(group, []):
            if not (os.path.isdir(cells[a][0]) and os.path.isdir(cells[b][0])):
                continue
            pt, n, lo, hi, kept = paired_diff(rng, cells, a, b)
            sig = "excludes 0" if lo > 0 or hi < 0 else "contains 0"
            print(f"   paired {a.strip()} - {b.strip()}: {pt:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  "
                  f"{sig}  (n={n} shared items, {kept}/{B} resamples)")


if __name__ == "__main__":
    sys.exit(main())
