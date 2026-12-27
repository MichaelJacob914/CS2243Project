"""tau_noise per VLA setting: the chain fraction k/K where DSRL keeps half its k=0 gain.

Reads results/exp38/u1_points.csv (gain_ratio = gain at k / gain at k=0, so 1 at k=0) and linearly
interpolates the first crossing of 0.5 per task. K = 10 for every setting in the file.
GR00T (K = 4) never drops below half within its chain (exp35), so its tau_noise is only bounded: > 0.75.
Stdlib only.
"""
import csv
from collections import defaultdict
from statistics import median

K = 10
points = defaultdict(lambda: [(0, 1.0)])
with open("results/exp38/u1_points.csv") as f:
    for row in csv.DictReader(f):
        points[(row["model"], row["benchmark"], row["task"])].append((int(row["k"]), float(row["gain_ratio"])))


def half_crossing(curve):
    curve = sorted(curve)
    for (k0, r0), (k1, r1) in zip(curve, curve[1:]):
        if r0 >= 0.5 > r1:
            return (k0 + (k1 - k0) * (r0 - 0.5) / (r0 - r1)) / K
    return None  # never below half on the measured grid


by_setting = defaultdict(list)
for (model, bench, task), curve in sorted(points.items()):
    tau = half_crossing(curve)
    by_setting[(model, bench)].append(tau)
    grid = " ".join(f"k{k}:{r:.2f}" for k, r in sorted(curve))
    print(f"{model:8s} {bench:11s} {task:10s} tau_noise={tau:.2f}   {grid}")
for (model, bench), taus in by_setting.items():
    print(f"{model:8s} {bench:11s} median {median(taus):.2f}  range {min(taus):.2f}-{max(taus):.2f}")
print("gr00t    robocasa    4 tasks    tau_noise > 0.75 (no decline through k=3 of K=4)")
