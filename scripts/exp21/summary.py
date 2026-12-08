"""exp21 summary: gradient guidance at step sets vs branch-and-select at step k, pi0.5 (pi05_pipeline.py outputs).

Reads every DIR/*/episodes.csv (first occurrence of a (condition, task, init) wins) and pairs each condition with
base on the same (task, init) (same x_T stream). Prints per condition: n, the outcome rate and its paired gain vs
base (se over episodes), the instructed-object lift rate, the fraction of chunks where a non-base candidate was
executed (select only), mean executed action change and the per-chunk sampler time relative to base.
Outcome = task success, or with --redirect the lift of the redirect target (the episode ends there).
    python scripts/exp21/summary.py DIR [--redirect] [--exclude_target_suffix _to_robot0_eef]"""

import argparse
import csv
import glob
import math
import os
import re

import numpy as np


def order_key(cond):
    if cond == "base":
        return (0, 0, 0, 0.0)
    m = re.match(r"b(\d+):(\d+)", cond)
    if m:
        return (1, int(m.group(2)), int(m.group(1)), 0.0)
    m = re.fullmatch(r"r(\d+)", cond)
    if m:
        return (1, 0, int(m.group(1)), 0.0)
    setting, lam = cond.split(":")
    lo, _, hi = setting[1:].partition("-") if setting != "all" else ("0", "", "9")
    return (2, 1 if hi else 0, int(lo) * 10 + int(hi or lo), float(lam))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--redirect", action="store_true")
    p.add_argument("--exclude_target_suffix", default=None, help="drop episodes whose target_obj ends with this")
    a = p.parse_args()
    rows, seen = {}, set()
    for f in sorted(glob.glob(os.path.join(a.dir, "*", "episodes.csv"))):
        for r in csv.DictReader(open(f)):
            key = (r["condition"], r["task"], r["init"])
            if key in seen:
                continue
            seen.add(key)
            if a.exclude_target_suffix and r.get("target_obj", "").endswith(a.exclude_target_suffix):
                continue
            rows.setdefault(r["condition"], {})[(r["task"], r["init"])] = r
    base = rows.get("base", {})
    if not base:
        print("no base rows yet")
        return
    out = "lifted" if a.redirect else "success"
    t_base = np.nanmean([float(r["sample_s"]) for r in base.values()])
    print(f"{a.dir}: outcome = {out}; base {np.mean([int(r[out]) for r in base.values()]):.3f} ({len(base)} eps), "
          f"base sampler {t_base:.2f} s/chunk")
    print(f"{'condition':>14} {'n':>4} {out:>7} {'gain':>7} {'se':>6} {'instr':>6} {'applied':>7} {'disp':>6} "
          f"{'time':>6}")
    for cond in sorted(rows, key=order_key):
        v = rows[cond]
        keys = [k for k in v if k in base]
        if not keys:
            continue
        d = np.array([int(v[k][out]) - int(base[k][out]) for k in keys], float)
        se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
        f = lambda key: float(np.nanmean([float(v[k].get(key) or "nan") for k in keys]))  # noqa: E731
        print(f"{cond:>14} {len(keys):>4} {f(out):>7.3f} {d.mean():>+7.3f} {se:>6.3f} {f('lifted_instr'):>6.3f} "
              f"{f('applied'):>7.3f} {f('disp'):>6.3f} {f('sample_s') / t_base:>5.2f}x")


if __name__ == "__main__":
    main()
