"""exp24: does the exp22 step estimator, with its per-policy push D* fixed from the attractor-only calibration, predict
the best select step under the collision-aware energy? Truth: target-gap rate per (N, k) of the aligned runs; estimates:
exp22/avoid_estimators.py with --obstacle_weight 100 --obstacle_margin 0.04 (exp24/est_aligned). Prints per cell and N
the true best k, the rules' picks and the per-k push, then the mean regret of each rule.
    python scripts/exp24/aligned_estimator.py"""

import collections
import csv
import re

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
D_STAR = {"avoid_m1": 2.014e-3, "avoid_m2": 2.658e-3, "avoid_m3": 1.835e-3}  # exp22 per-policy calibration
TRUTH = {("avoid_m1", 5): f"{S}/exp22/obstacle_nscan/m04_g5", ("avoid_m1", 6): f"{S}/exp24/aligned/m1/m6_margin0.04",
         ("avoid_m2", 5): f"{S}/exp24/aligned/m2/m5_margin0.04", ("avoid_m2", 7): f"{S}/exp24/aligned/m2/m7_margin0.04",
         ("avoid_m3", 5): f"{S}/exp24/heldout_obst/m3/m5_margin0.04",
         ("avoid_m3", 8): f"{S}/exp24/heldout_obst/m3/m8_margin0.04"}


def truth(run_dir):
    rows = collections.defaultdict(list)
    for r in csv.DictReader(open(f"{run_dir}/episodes.csv")):
        if m := re.fullmatch(r"b(\d+):(\d+)", r["condition"]):
            rows[int(m[2]), int(m[1])].append(int(r["target_mode"]))
    return {key: sum(v) / len(v) for key, v in rows.items()}


def main():
    regret = collections.defaultdict(list)
    for (pol, gap), run_dir in TRUTH.items():
        est = collections.defaultdict(dict)
        for r in csv.DictReader(open(f"{S}/exp24/est_aligned/{pol}/estimates.csv")):
            if int(r["mode"]) == gap:
                est[int(r["N"])][int(r["k"])] = float(r["push"]), float(r["gain"])
        t = truth(run_dir)
        for n in sorted({n for n, _ in t}):
            ks = [k for k in range(8) if (n, k) in t]
            if n not in est or not ks:
                continue
            best = max(ks, key=lambda k: t[n, k])
            picks = {"push-cal": min(ks, key=lambda k: abs(est[n][k][0] - D_STAR[pol])),
                     "push-free": min(ks, key=lambda k: abs(est[n][k][0] - est[2][0][0])),
                     "max-gain": max(ks, key=lambda k: est[n][k][1]), "k0": 0, "k3": 3}
            for rule, k in picks.items():
                regret[rule].append(t[n, best] - t[n, k])
            print(f"{pol} g{gap} N={n:<2} best k{best} ({t[n, best]:.2f}) | "
                  + " ".join(f"{rule} k{k} ({t[n, k]:.2f})" for rule, k in picks.items())
                  + " | push x1e3: " + " ".join(f"{est[n][k][0] * 1e3:.2f}" for k in ks))
    print("mean regret over", len(regret["k0"]), "cells:", {r: round(sum(v) / len(v), 3) for r, v in regret.items()})


if __name__ == "__main__":
    main()
