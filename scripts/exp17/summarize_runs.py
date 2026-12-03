"""exp17: det success of every LIBERO-PRO DSRL run at each eval, one row per (task, k, seed), plus per (task, k) the
mean over seeds. Usage: python scripts/exp17/summarize_runs.py [runs_dir] (default $PI05/adsrl_runs/exp17)."""

import csv
import os
import re
import sys
from collections import defaultdict

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/adsrl_runs/exp17"
NAME = re.compile(r"pi05_(?P<suite>.+)_(?P<tt>t\d+|mt[\d-]+)_qf10_k(?P<k>\d+)_.*_s(?P<seed>\d+)$")
STEPS = list(range(0, 400001, 50000))


def det_curve(path):
    """det success at the eval nearest each 50k mark (evals land a few hundred steps past it); None if not reached."""
    rows = [r for r in csv.DictReader(open(path)) if r["mode"] == "det"]
    pts = {int(r["env_steps"]): float(r["success"]) for r in rows}
    out = []
    for s in STEPS:
        near = [e for e in pts if s <= e < s + 25000]
        out.append(pts[min(near)] if near else None)
    return out


runs = defaultdict(dict)
for name in sorted(os.listdir(ROOT)):
    m = NAME.match(name)
    f = os.path.join(ROOT, name, "eval_summary.csv")
    if m and os.path.exists(f):
        runs[(m["tt"], int(m["k"]))][int(m["seed"])] = det_curve(f)

fmt = lambda v: "  -  " if v is None else f"{v:5.2f}"
print("task  k  seed | det success at " + " ".join(f"{s // 1000:>4}k" for s in STEPS))
for (tt, k), seeds in sorted(runs.items(), key=lambda x: (x[0][0], x[0][1])):
    for sd, c in sorted(seeds.items()):
        print(f"{tt:5s} {k:2d}  s{sd}  | " + " ".join(fmt(v) for v in c))
    if len(seeds) > 1:
        mean = [None if any(c[i] is None for c in seeds.values()) else sum(c[i] for c in seeds.values()) / len(seeds)
                for i in range(len(STEPS))]
        print(f"{tt:5s} {k:2d}  mean | " + " ".join(fmt(v) for v in mean))
