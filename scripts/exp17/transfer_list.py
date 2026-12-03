"""Print the EVALS string for scripts/exp17/slurm/transfer.sbatch: every finished single-task LIBERO-PRO agent
(det eval at >= 390k env steps) of the given seeds, evaluated zero-shot on every other task of the target suites.
Usage: python scripts/exp17/transfer_list.py SEEDS(comma) TARGET_SUITES(comma) N_GPUS"""

import csv
import os
import re
import sys

ROOT = "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/adsrl_runs/exp17"
NAME = re.compile(r"pi05_(?P<suite>.+)_t(?P<task>\d+)_qf10_k(?P<k>\d+)_xtfull_lf3_abase_b2\.5_s(?P<seed>\d+)$")
seeds = {int(s) for s in sys.argv[1].split(",")}
targets = sys.argv[2].split(",")
n_gpus = int(sys.argv[3])

items = []
for name in sorted(os.listdir(ROOT)):
    m = NAME.match(name)
    f = os.path.join(ROOT, name, "eval_summary.csv")
    if not (m and int(m["seed"]) in seeds and os.path.exists(f)):
        continue
    if not any(r["mode"] == "det" and int(r["env_steps"]) >= 390000 for r in csv.DictReader(open(f))):
        continue
    for ts in targets:
        for tt in range(10):
            if ts == m["suite"] and tt == int(m["task"]):
                continue
            items.append(f"{m['suite']}|{m['task']}|{m['k']}|{m['seed']}|{ts}|{tt}")
lists = ["; ".join(items[i::n_gpus]).replace("; ", ";") for i in range(n_gpus)]
print("#".join(lists))
print(f"{len(items)} evals", file=sys.stderr)
