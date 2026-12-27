"""Shared reader and table printer for the exp32 "is the window a chain fraction?" tests.

Both tests vary one knob of the sampler and ask whether the steering window stays at the same chain fraction:
  A10 (a10_stepcount_table.py)  varies the number of sampling steps K;
  A11 (a11_dimension_table.py)  varies the state dimension at fixed K, via SD3.5's generation resolution.

Reads raw run_bench CSVs (stdlib only; the login python3 has no numpy). Gains are paired per item against that
item's own unsteered sample, so a reference cell may use more items than the new cells without biasing the
comparison; the item count is reported per row.
"""
import csv
import os

E32 = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp32_image_bench"
LAM = "0.15"


def read_rows(d, task):
    rows = []
    for fn in sorted(os.listdir(d)):
        if fn.startswith("results_shard") and fn.endswith(".csv"):
            with open(os.path.join(d, fn)) as f:
                rows += [r for r in csv.DictReader(f) if r["task"] == task]
    return rows


def paired_gains(rows, metric, method, cond_of):
    """Mean over items of metric(method at k) - metric(base), per k, using only items that have both."""
    base = {int(r["item"]): float(r[metric]) for r in rows if r["method"] == "base" and r[metric] not in ("", None)}
    per_k = {}
    for r in rows:
        if r["method"] != method or r[metric] in ("", None):
            continue
        k = cond_of(r)
        if k is None or int(r["item"]) not in base:
            continue
        per_k.setdefault(k, []).append(float(r[metric]) - base[int(r["item"])])
    out = {}
    for k, v in sorted(per_k.items()):
        m = sum(v) / len(v)
        se = (sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)) ** 0.5 if len(v) > 1 else 0.0
        out[k] = (m, len(v), se)
    return out, len(base)


def half_point(curve):
    """Step where the gain first falls to half its k=0 value, linearly interpolated; None if it never does."""
    ks = sorted(curve)
    g0 = curve[ks[0]][0]
    if g0 <= 0:
        return None
    for a, b in zip(ks, ks[1:]):
        va, vb = curve[a][0], curve[b][0]
        if va >= g0 / 2 > vb:
            return a + (b - a) * (va - g0 / 2) / (va - vb)
    return None


def bon_k(r):
    return int(r["cond"].split("_")[0][1:]) if r["cond"].endswith("_n8") else None


def guide_k(r):
    return int(r["cond"].split("_")[0][1:]) if r["cond"].endswith(f"_l{LAM}") else None


def report(cells, axis_name, K_of):
    """cells: name -> (task, metric, {axis value: results directory}). K_of(axis value) gives that cell's K,
    so every time is printed as a chain fraction k/K."""
    for cell, (task, metric, dirs) in cells.items():
        print(f"\n=== {cell}  (task {task}, metric {metric}) ===")
        print(f"{axis_name:>8} {'n':>4} | {'bon8 best':>20} {'bon8 k0':>10} {'half at':>14} | {'guide1 .15 best':>24}")
        for val in sorted(dirs):
            d, K = dirs[val], K_of(val)
            if not os.path.isdir(d):
                print(f"{val:>8}  (missing {d})")
                continue
            rows = read_rows(d, task)
            if not rows:
                print(f"{val:>8}  (no rows yet)")
                continue
            bon, n = paired_gains(rows, metric, "bon", bon_k)
            gui, _ = paired_gains(rows, metric, "guide1", guide_k)
            if not bon:
                print(f"{val:>8} {n:>4}  (no bon rows yet)")
                continue
            kb, (vb, _, sb) = max(bon.items(), key=lambda t: t[1][0])
            k0 = min(bon)
            hp = half_point(bon)
            if gui:
                kg, (vg, _, sg) = max(gui.items(), key=lambda t: t[1][0])
                gtxt = f"k{kg} f={kg / K:.2f} {vg:+.2f}+-{sg:.2f}"
            else:
                gtxt = "(pending)"
            htxt = f"k{hp:.1f} f={hp / K:.3f}" if hp is not None else "never"
            print(f"{val:>8} {n:>4} | k{kb} f={kb / K:.2f} {vb:+.2f}+-{sb:.2f} | "
                  f"{bon[k0][0]:+.2f}+-{bon[k0][2]:.2f} | {htxt:>14} | {gtxt:>24}")
            print("       bon8 by fraction: " +
                  "  ".join(f"{k / K:.2f}:{v:+.2f}" for k, (v, _, _) in sorted(bon.items())))
            if gui:
                print("       guide1 by fraction: " +
                      "  ".join(f"{k / K:.2f}:{v:+.2f}" for k, (v, _, _) in sorted(gui.items())))
