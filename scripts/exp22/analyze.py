"""exp22: do cheap pre-deployment estimates pick the best branch-and-select step on D3IL Avoid?

Truth: scripts/exp22/truth_table.py output (target-gap rate per policy, gap, N, k from steered rollouts).
Estimates: scripts/exp22/avoid_estimators.py outputs (open-loop push / gain / risk per policy, gap, N, k).
Rules, each giving one k per (policy, gap, N):
  window      k = 3 for avoid_m1 (exp15's preregistered window rule; energy- and N-free)
  max-gain    argmax_k gain (largest open-loop energy drop; the naive choice)
  gain-safe   argmax_k gain * (1 - risk)   (energy drop discounted by obstacle-entry rate; calibration-free)
  push-cal    argmin_k |push(k, N) - D*|, D* = mean estimated push at the true best k over the CALIBRATION cells
              (--cal "policy:gap:N" list, default avoid_m1 gap 5 N=4; D* per policy when that policy has a calibration
              cell, else pooled); the calibration cells are excluded from the score
  push-free   argmin_k |push(k, N) - push(0, 2)|   (D* = best-of-2 fresh-sample change of the same policy and gap)
Per test cell: predicted k, its true target rate, the best true rate and the regret (best - predicted).
    python scripts/exp22/analyze.py TRUTH.csv EST_GLOB [--cal avoid_m1:5:4]"""

import argparse
import csv
import glob
from collections import defaultdict

import numpy as np


def read(paths):
    return [dict(r) for p in paths for r in csv.DictReader(open(p))]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("truth")
    p.add_argument("est_glob")
    p.add_argument("--cal", nargs="+", default=["avoid_m1:5:4"])
    p.add_argument("--out", default=None)
    a = p.parse_args()
    truth = defaultdict(dict)  # (policy, mode, N) -> k -> target rate
    for r in read([a.truth]):
        if int(r["N"]) > 1:
            truth[(r["policy"], int(r["mode"]), int(r["N"]))][int(r["k"])] = float(r["target"])
    est = defaultdict(dict)  # (policy, mode, N) -> k -> row
    for r in read(sorted(glob.glob(a.est_glob))):
        est[(r["policy"], int(r["mode"]), int(r["N"]))][int(r["k"])] = {x: float(r[x]) for x in
                                                                       ("push", "gain", "risk")}
    cal = {(c.split(":")[0], int(c.split(":")[1]), int(c.split(":")[2])) for c in a.cal}
    cal_push = defaultdict(list)  # policy -> estimated push at the true best k of its calibration cells
    for c in cal:
        if c in truth and c in est:
            cal_push[c[0]].append(est[c][max(truth[c], key=truth[c].get)]["push"])
    d_global = np.mean([x for v in cal_push.values() for x in v])
    d_star = {pol: np.mean(v) for pol, v in cal_push.items()}  # per-policy D*, else the pooled one
    rules = {
        "window": lambda key, e: 3 if key[0] == "avoid_m1" else None,
        "max-gain": lambda key, e: max(e, key=lambda k: e[k]["gain"]),
        "gain-safe": lambda key, e: max(e, key=lambda k: e[k]["gain"] * (1 - e[k]["risk"])),
        "push-cal": lambda key, e: min(e, key=lambda k: abs(e[k]["push"] - d_star.get(key[0], d_global))),
        "push-free": lambda key, e: min(e, key=lambda k: abs(e[k]["push"] - est[(key[0], key[1], 2)][0]["push"])),
    }
    lines = [f"D* (push-cal) per policy: " + ", ".join(f"{p} {v * 1e3:.3f}e-3" for p, v in d_star.items())
             + f"; others use the pooled {d_global * 1e3:.3f}e-3 (calibration cells {sorted(cal)})", "",
             "| policy | gap | N | true best k (rate) | " + " | ".join(rules) + " |",
             "|---|---|---|---|" + "---|" * len(rules)]
    regrets = defaultdict(list)
    for key in sorted(truth):
        t, e = truth[key], est.get(key)
        if not e or len(t) < 8 or max(t.values()) == 0:  # need the full k sweep and a reachable target
            continue
        kb = max(t, key=t.get)
        cells = []
        for name, rule in rules.items():
            k = rule(key, e)
            if k is None:
                cells.append("–")
                continue
            if not (name == "push-cal" and key in cal):
                regrets[name].append(t[kb] - t[k])
            cells.append(f"k{k} ({t[k]:.2f})" + (" cal" if name == "push-cal" and key in cal else ""))
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | k{kb} ({t[kb]:.2f}) | " + " | ".join(cells) + " |")
    lines += ["", "mean regret over test cells (best true rate - rate at the predicted k):"]
    lines += [f"  {n}: {np.mean(r):.3f} over {len(r)} cells" for n, r in regrets.items()]
    print("\n".join(lines))
    if a.out:
        open(a.out, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
