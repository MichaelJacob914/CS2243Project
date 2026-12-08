"""exp23: do the exp22 pre-deployment step estimates pick the best branch-and-select step on robomimic?

Truth: exp23 select rollouts (paired success gain vs base per task, N, k; scripts/exp23/summary.py's pairing). Only
(task, N) with the full k sweep are scored. Estimates: scripts/exp23/robomimic_estimators.py outputs
(ROOT/est/<task>/estimates.csv: open-loop push, gain, spread per N, k).
Rules, each giving one k per (task, N):
  k0          plain best-of-N over fresh x_T (the default without a step choice)
  fixed-cal   the true best k of the calibration cell, for every N (N-free)
  max-gain    argmax_k open-loop energy drop (the naive choice)
  push-cal    argmin_k |push(k, N) - D*|, D* = push at the true best k of the calibration cell (--cal task:N),
              used for every task (one D* per run: robomimic actions share env units)
  push-free   argmin_k |push(k, N) - push(0, 2)|   (no calibration)
  avoid-D*    argmin_k |push(k, N) / spread(k0) - r*|, r* = the exp22 Avoid calibration's D* / Avoid spread(k0)
              (--avoid_est, --avoid_cal policy:gap:N), i.e. push in units of the policy's own fresh-sample spread
The calibration cell is excluded from the scores. Regret = best true gain - true gain at the predicted k.
    python scripts/exp23/estimator_analysis.py ROOT [--cal can:4] [--out FILE]"""

import argparse
import csv
import os
import re
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import load, paired  # noqa: E402

EXP22 = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp22"


def truth_table(root, tasks):
    truth = defaultdict(dict)  # (task, N) -> k -> paired gain
    for task in tasks:
        rows = load(os.path.join(root, task))
        for c, v in rows.items():
            m = re.fullmatch(r"b(\d+):(\d+)", c)
            if m:
                truth[(task, int(m.group(2)))][int(m.group(1))] = paired(v, rows["base"])[0]
    return truth


def avoid_ratio(est_csv, truth_csv, cal):
    """exp22 Avoid D* (push at the true best k of the calibration cell) / that policy's spread at k0."""
    pol, gap, n = cal.split(":")
    t = {int(r["k"]): float(r["target"]) for r in csv.DictReader(open(truth_csv))
         if (r["policy"], r["mode"], r["N"]) == (pol, gap, n)}
    e = {int(r["k"]): r for r in csv.DictReader(open(est_csv)) if (r["mode"], r["N"]) == (gap, n)}
    kb = max(t, key=t.get)
    return float(e[kb]["push"]) / float(e[0]["spread"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root")
    p.add_argument("--tasks", nargs="+", default=["can", "square"])
    p.add_argument("--cal", default="can:4")
    p.add_argument("--avoid_cal", default="avoid_m1:5:4")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    truth = truth_table(a.root, a.tasks)
    est = defaultdict(dict)  # (task, N) -> k -> {push, gain, spread}
    for task in a.tasks:
        for r in csv.DictReader(open(os.path.join(a.root, "est", task, "estimates.csv"))):
            est[(task, int(r["N"]))][int(r["k"])] = {x: float(r[x]) for x in ("push", "gain", "spread")}
    cal = (a.cal.split(":")[0], int(a.cal.split(":")[1]))
    k_cal = max(truth[cal], key=truth[cal].get)
    d_star = est[cal][k_cal]["push"]
    pol = a.avoid_cal.split(":")[0]
    r_star = avoid_ratio(f"{EXP22}/est/{pol}/estimates.csv", f"{EXP22}/truth.csv", a.avoid_cal)
    rules = {
        "k0": lambda key, e: 0,
        "fixed-cal": lambda key, e: k_cal,
        "max-gain": lambda key, e: max(e, key=lambda k: e[k]["gain"]),
        "push-cal": lambda key, e: min(e, key=lambda k: abs(e[k]["push"] - d_star)),
        "push-free": lambda key, e: min(e, key=lambda k: abs(e[k]["push"] - est[(key[0], 2)][0]["push"])),
        "avoid-D*": lambda key, e: min(e, key=lambda k: abs(e[k]["push"] / e[0]["spread"] - r_star)),
    }
    lines = [f"push-cal: D* = {d_star:.4f} (push at the true best k{k_cal} of {a.cal}); avoid-D*: r* = {r_star:.3f} "
             f"(Avoid {a.avoid_cal} D* / its spread(k0)); robomimic spread(k0): "
             + ", ".join(f"{t} {est[(t, 2)][0]['spread']:.4f}" for t in a.tasks), "",
             "| task | N | true best k (gain) | " + " | ".join(rules) + " |", "|---|---|---|" + "---|" * len(rules)]
    regrets = defaultdict(list)
    for key in sorted(truth):
        t, e = truth[key], est.get(key)
        if not e or set(t) != set(e):  # need the full k sweep
            continue
        kb = max(t, key=t.get)
        cells = []
        for name, rule in rules.items():
            k = rule(key, e)
            held_in = key == cal and name in ("push-cal", "fixed-cal")
            if not held_in:
                regrets[(name, key[0])].append(t[kb] - t[k])
            cells.append(f"k{k} ({t[k]:+.2f})" + (" cal" if held_in else ""))
        lines.append(f"| {key[0]} | {key[1]} | k{kb} ({t[kb]:+.2f}) | " + " | ".join(cells) + " |")
    lines += ["", "mean regret over test cells (best true gain - gain at the predicted k):"]
    for task in a.tasks:
        lines.append(f"  {task}: " + ", ".join(f"{n} {np.mean(regrets[(n, task)]):.3f} ({len(regrets[(n, task)])})"
                                               for n in rules if regrets[(n, task)]))
    lines += ["", "open-loop push by k (rows N), for reference:"]
    for key in sorted(est):
        lines.append(f"  {key[0]} N={key[1]:<3}" + " ".join(f"k{k}:{v['push']:.4f}" for k, v in sorted(est[key].items())))
    print("\n".join(lines))
    if a.out:
        open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
