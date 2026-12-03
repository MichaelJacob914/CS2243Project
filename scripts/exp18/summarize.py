"""Summaries for exp18 (tickets at step k) and the exp17 DSRL zero-shot transfer evals, LIBERO-PRO object x0.3.

Base rate per task = the no-ticket rows of all ticket runs pooled (held-out init states 25-49, 25 episodes per run).
Tickets: success of the best searched shared ticket (shared0) and the mean of the top-3 shared tickets, on the search
tasks (0 1 2 5 6 9) and on the never-searched tasks (3 4 7 8); per-task tickets on their own task.
DSRL: final det eval of each single-task agent on its own task (eval_summary.csv) and its det eval on each other task
(eval_transfer_*.csv, 50 episodes, one per init state). Delta = success - base of the target task.
Usage: python scripts/exp18/summarize.py"""

import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

PI05 = "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05"
X3 = "libero_object_temp_x0.3"
KS = (0, 3, 6, 9)
SEEDS = (0, 1, 2)  # ticket seeds: independent ticket draws and search init states
SEARCH, UNSEEN = (0, 1, 2, 5, 6, 9), (3, 4, 7, 8)


def ticket_rows(k, seed):
    return list(csv.DictReader(open(f"{PI05}/exp18/x03/k{k}_s{seed}/eval.csv")))


def pooled_base():
    s, n = defaultdict(int), defaultdict(int)
    for k in KS:
        for r in (r for seed in SEEDS for r in ticket_rows(k, seed)):
            if r["label"] == "base":
                s[int(r["task"])] += int(r["successes"])
                n[int(r["task"])] += int(r["episodes"])
    return {t: s[t] / n[t] for t in s}


def rate(rows, label_prefix, task):
    sel = [r for r in rows if r["label"].startswith(label_prefix) and int(r["task"]) == task]
    return np.mean([int(r["successes"]) / int(r["episodes"]) for r in sel]) if sel else np.nan


def tickets(base):
    print("== tickets (exp18): mean success, delta vs pooled base in brackets")
    b_s, b_u = np.mean([base[t] for t in SEARCH]), np.mean([base[t] for t in UNSEEN])
    print(f"base: search tasks {b_s:.3f}, unseen tasks {b_u:.3f}  (per task {', '.join(f'{t}:{base[t]:.2f}' for t in sorted(base))})")
    print(f"{'k':>3} {'seed':>4} {'shared0 search':>16} {'shared0 unseen':>16} {'top3 search':>14} {'top3 unseen':>14} {'per-task own':>14}")
    for k in KS:
        per_seed = [ticket_stats(ticket_rows(k, seed)) for seed in SEEDS]
        for seed, st in list(zip(SEEDS, per_seed)) + [("mean", np.mean(per_seed, 0))]:
            refs = (b_s, b_u, b_s, b_u, b_s)
            print(f"{k:>3} {seed:>4} " + " ".join(f"{v:>6.3f} [{v - r:+.3f}]" for v, r in zip(st, refs)))


def ticket_stats(rows):
    """(shared0 search, shared0 unseen, top-3 mean search, top-3 mean unseen, per-task ticket on its own task)."""
    s0s = np.mean([rate(rows, "shared0", t) for t in SEARCH])
    s0u = np.mean([rate(rows, "shared0", t) for t in UNSEEN])
    top3 = {t: np.mean([rate(rows, f"shared{i}", t) for i in range(3)]) for t in SEARCH + UNSEEN}
    own = []
    for t in SEARCH:
        pt = [r for r in rows if "per_task" in r["label"] and int(r["task"]) == t]
        own.append(int(pt[0]["successes"]) / int(pt[0]["episodes"]))
    return s0s, s0u, np.mean([top3[t] for t in SEARCH]), np.mean([top3[t] for t in UNSEEN]), np.mean(own)


def last_det(path):
    det = [r for r in csv.DictReader(open(path)) if r["mode"] == "det"]
    return float(det[-1]["success"])


def dsrl_transfer(base):
    print("\n== DSRL single-task agents (exp17): own task final det, zero-shot det on the 9 other tasks")
    pat = re.compile(rf"pi05_{re.escape(X3)}_t(\d)_qf10_k(\d)_.*_s(\d)$")
    own, xfer = defaultdict(list), defaultdict(list)  # k -> [delta]
    matrix = defaultdict(list)  # (src, k, tgt) -> [success]
    for d in sorted(glob.glob(f"{PI05}/adsrl_runs/exp17/pi05_{X3}_t*")):
        m = pat.search(os.path.basename(d))
        src, k = int(m.group(1)), int(m.group(2))
        if not os.path.exists(f"{d}/eval_summary.csv"):  # never-trained run directory (cancelled before its first eval)
            continue
        own[k].append(last_det(f"{d}/eval_summary.csv") - base[src])
        matrix[(src, k, src)].append(last_det(f"{d}/eval_summary.csv"))
        for f in glob.glob(f"{d}/eval_transfer_{X3}_t*.csv"):
            tgt = int(f.rsplit("_t", 1)[1].split(".")[0])
            s = last_det(f)
            matrix[(src, k, tgt)].append(s)
            xfer[k].append((tgt, s - base[tgt]))
    print(f"{'k':>3} {'n agents':>8} {'own delta':>10} {'xfer delta all':>15} {'xfer delta unseen(3478)':>24} {'xfer delta 3,8':>15}")
    for k in sorted(own):
        allx = [d for _, d in xfer[k]]
        un = [d for t, d in xfer[k] if t in UNSEEN]
        u38 = [d for t, d in xfer[k] if t in (3, 8)]
        print(f"{k:>3} {len(own[k]):>8} {np.mean(own[k]):>+10.3f} {np.mean(allx):>+15.3f} {np.mean(un):>+24.3f} {np.mean(u38):>+15.3f}")
    print("\nper source task x k: mean det success on each target (seeds averaged); own task in brackets")
    tgts = list(range(10))
    print(f"{'src':>3} {'k':>2} " + " ".join(f"{t:>6}" for t in tgts))
    print(f"{'base':>6} " + " ".join(f"{base[t]:>6.2f}" for t in tgts))
    for src in SEARCH:
        for k in sorted({k for (s, k, _) in matrix if s == src}):
            cells = []
            for t in tgts:
                v = np.mean(matrix[(src, k, t)]) if matrix[(src, k, t)] else np.nan
                cells.append(f"[{v:.2f}]" if t == src else f"{v:>6.2f}")
            print(f"{src:>3} {k:>2} " + " ".join(f"{c:>6}" for c in cells))


def main():
    base = pooled_base()
    tickets(base)
    dsrl_transfer(base)


if __name__ == "__main__":
    main()
