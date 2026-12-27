"""Where the pi0.5 / RoboCasa steering window sits per task, WITH an interval.

The image side reports a half-gain point -- the chain fraction at which half the k = 0 advantage is gone -- with
an item bootstrap behind it (exp32, scripts/exp32/half_gain_bootstrap.py). The robot k-sweeps have been read off
by eye so far. This computes the same statistic on them and, more to the point, how uncertain it is: each
evaluation stores its individual episode outcomes, so the episodes can be resampled.

Per k: gain(k) = mean final stochastic success of the runs at that k - the unsteered base success. The curve is
normalized by the gain at k = 0 and the half-gain point is the interpolated first crossing of 0.5. One bootstrap
replicate resamples the episodes of every evaluation, base and final, and repeats the whole chain, so the
interval carries the base evaluations' noise as well as the final ones'.

Two sources, selected with --source:

  summary  (default)  the 50-episode evaluations written during training (eval_summary.csv). Each run has its own
                      base evaluation, and the runs at one k are compared with their own bases.
  eval200             the 200-episode re-evaluations of the finished checkpoints (exp38/eval200/eval200.csv,
                      produced by eval_checkpoint.py). Steering is off in a base evaluation, so every run of a
                      task estimates the same base quantity; that source therefore scores ONE 200-episode base
                      per task and shares it across the task's k values. A replicate resamples the shared base
                      once, so its noise is correctly carried into every k rather than averaged away.

Only runs on the clipped recipe (q_bound == 1) at the standard 300k budget are used, so the arms are matched;
the misnamed unclipped pair of 2026-12-25 is excluded automatically by that filter. Stdlib only.
"""
import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

RUNS = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa/exp38/runs"
EVAL200 = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa/exp38/eval200/eval200.csv"
B = 2000
BUDGET = 300_000
K = 10  # pi0.5 flow steps


def bits(s):
    return [int(c) for c in s]


def clipped_runs():
    """run directory name -> (task, k) for the runs on the matched recipe and budget."""
    out = {}
    for d in sorted(os.listdir(RUNS)):
        info = os.path.join(RUNS, d, "run_info.json")
        if not os.path.exists(info):
            continue
        a = json.load(open(info))["args"]
        if a.get("q_bound") == 1 and a.get("total_env_steps") == BUDGET and a.get("k") is not None:
            out[d] = (a["task"], a["k"])
    return out


def load_summary():
    """task -> {"ks": {k: [(base episodes, final episodes), ...]}, "base": None} from the training-time evals."""
    out = defaultdict(lambda: {"ks": defaultdict(list), "base": None})
    for d, (task, k) in clipped_runs().items():
        rows = list(csv.DictReader(open(f"{RUNS}/{d}/eval_summary.csv")))
        base = [r for r in rows if r["mode"] == "base" and r.get("successes")]
        fin = [r for r in rows if r["mode"] == "stoch" and r.get("successes")]
        if base and fin:
            out[task]["ks"][k].append((bits(base[0]["successes"]), bits(fin[-1]["successes"])))
    return out


def load_eval200(path):
    """task -> {"ks": {k: [(None, final episodes), ...]}, "base": shared base episodes} from the re-evaluations."""
    out = defaultdict(lambda: {"ks": defaultdict(list), "base": None})
    runs = clipped_runs()
    # One row per (run, mode): a job that is requeued mid-sweep can append a second row for the same
    # evaluation, and counting it twice would silently weight that run double. The last row wins.
    latest = {}
    for r in csv.DictReader(open(path)):
        if r["run"] == "run" or not r.get("successes"):  # a duplicated header, if one is ever written
            continue
        if r["run"] in runs:
            latest[(r["run"], r["mode"])] = r["successes"]
    for (run, mode), succ in latest.items():
        task, k = runs[run]
        if mode == "base":
            if out[task]["base"] is not None:
                raise SystemExit(f"{task}: base evaluations from two different runs in {path}; "
                                 f"the shared base is ambiguous")
            out[task]["base"] = bits(succ)
        elif mode == "stoch":
            out[task]["ks"][k].append((None, bits(succ)))
    for task, d in out.items():
        if d["base"] is None:
            raise SystemExit(f"{task}: no base evaluation in {path}")
    return out


def expected_runs():
    """task -> how many runs the matched filter selects, so a partial sweep is not read as a finished one."""
    n = defaultdict(int)
    for task, _ in clipped_runs().values():
        n[task] += 1
    return n


def half_point(curve):
    """Interpolated first k where the normalized curve drops to 0.5, or None if it never does."""
    ks = sorted(curve)
    for a, b in zip(ks, ks[1:]):
        if curve[a] > 0.5 >= curve[b]:
            return a + (curve[a] - 0.5) / (curve[a] - curve[b]) * (b - a)
    return None


def curve_from(task_data, rng=None):
    """(k -> gain normalized by the k = 0 gain, or None if that gain is not positive; k -> gain).

    rng resamples episodes within every evaluation.
    """
    def m(v):
        if rng is not None:
            v = [v[rng.randrange(len(v))] for _ in v]
        return sum(v) / len(v)

    shared = m(task_data["base"]) if task_data["base"] is not None else None
    gains = {}
    for k, runs in task_data["ks"].items():
        if shared is None:  # each run against its own base, in that order, as the 50-episode reading did
            gains[k] = sum(m(f) - m(b) for b, f in runs) / len(runs)
        else:
            gains[k] = sum(m(f) for _, f in runs) / len(runs) - shared
    if 0 not in gains or gains[0] <= 0:
        return None, gains
    return {k: g / gains[0] for k, g in gains.items()}, gains


def pairwise(data, tasks, rng):
    """95% CI of the difference in half-gain fraction between every pair of tasks that has one.

    The tasks are separate runs, so a replicate resamples each task's evaluations independently and takes the
    difference of the two half-gain points it produces; a replicate where either task fails to cross is dropped.
    """
    draws = defaultdict(list)
    for _ in range(B):
        hp = {}
        for t in tasks:
            norm, _ = curve_from(data[t], rng)
            hp[t] = None if norm is None else half_point(norm)
        for i, a in enumerate(tasks):
            for b in tasks[i + 1:]:
                if hp[a] is not None and hp[b] is not None:
                    draws[(a, b)].append((hp[a] - hp[b]) / K)
    print("\npairwise difference in half-gain fraction (k/K), 95% CI:")
    for (a, b), d in draws.items():
        d.sort()
        lo, hi = d[int(.025 * len(d))], d[int(.975 * len(d))]
        mid = sum(d) / len(d)
        verdict = "excludes 0" if lo > 0 or hi < 0 else "contains 0"
        print(f"  {a} - {b}: {mid:+.3f}  [{lo:+.3f}, {hi:+.3f}]  {verdict}  ({len(d)}/{B} replicates)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["summary", "eval200"], default="summary")
    p.add_argument("--path", default=EVAL200, help="the eval200 csv, when --source eval200")
    args = p.parse_args()

    data = load_summary() if args.source == "summary" else load_eval200(args.path)
    episodes = "50-episode evaluations" if args.source == "summary" else "200-episode re-evaluations, shared base"
    rng = random.Random(0)
    print(f"pi0.5 / RoboCasa, clipped recipe, {BUDGET:,} env steps, {episodes}: "
          f"where half the k=0 gain is gone\n")
    print(f"{'task':>28} {'runs':>5} {'gain at k=0':>12} {'half-gain k':>12} {'as k/K':>8}  95% CI (k/K)")
    located = []
    want = expected_runs() if args.source == "eval200" else {}
    for task in sorted(data):
        td = data[task]
        n = sum(len(v) for v in td["ks"].values())
        if task in want and n < want[task]:
            print(f"{task:>28} {n:>5}   (incomplete: {n} of {want[task]} runs scored, skipped)")
            continue
        norm, gains = curve_from(td)
        # The bootstrap runs whatever the point estimate says: a k=0 gain that is zero or negative still
        # deserves an interval, since "steering does not help here" and "steering hurts here" are different
        # claims and only the interval separates them.
        draws, gain0 = [], []
        for _ in range(B):
            n_curve, n_gains = curve_from(td, rng)
            gain0.append(n_gains.get(0, 0.0))
            if n_curve is None:
                continue
            h = half_point(n_curve)
            if h is not None:
                draws.append(h / K)
        gain0.sort()
        lo0, hi0 = gain0[int(.025 * len(gain0))], gain0[int(.975 * len(gain0))]
        if norm is None or lo0 <= 0:  # no window to locate: either no gain at k=0, or none we can resolve
            verdict = ("steering at k=0 HURTS" if hi0 < 0 else
                       "gain at k=0 is not distinguishable from 0")
            print(f"{task:>28} {n:>5} {gains.get(0, float('nan')):>+12.2f}   "
                  f"({verdict}: 95% CI [{lo0:+.2f}, {hi0:+.2f}], no window to locate)")
            print("      gain by k: " + "  ".join(f"k{k}:{gains[k]:+.2f}" for k in sorted(gains)))
            continue
        hp = half_point(norm)
        if hp is None:
            # The gain never falls to half. Report whether it RISES: a task whose benefit grows with k is a
            # qualitatively different finding from one whose window merely extends past the measured k.
            kmax = max(gains)
            rise = sorted(g[1][kmax] - g[1][0] for g in (curve_from(td, rng) for _ in range(B)))
            rlo, rhi = rise[int(.025 * B)], rise[int(.975 * B)]
            trend = ("RISES with k" if rlo > 0 else "falls with k" if rhi < 0 else "is flat in k")
            print(f"{task:>28} {n:>5} {gains[0]:>+12.2f}   (never halves: gain at k=0 is "
                  f"[{lo0:+.2f}, {hi0:+.2f}] and the gain {trend}, "
                  f"k{kmax}-k0 = {(gains[kmax] - gains[0]):+.2f} [{rlo:+.2f}, {rhi:+.2f}])")
            print("      gain by k: " + "  ".join(f"k{k}:{gains[k]:+.2f}" for k in sorted(gains)))
            continue
        draws.sort()
        lo, hi = draws[int(.025 * len(draws))], draws[int(.975 * len(draws))]
        print(f"{task:>28} {n:>5} {gains[0]:>+12.2f} {hp:>12.1f} {hp / K:>8.2f}  "
              f"[{lo:.2f}, {hi:.2f}]  ({len(draws)}/{B} replicates crossed)")
        print("      gain by k: " + "  ".join(f"k{k}:{gains[k]:+.2f}" for k in sorted(gains)))
        located.append(task)
    if len(located) > 1:
        pairwise(data, located, rng)


if __name__ == "__main__":
    sys.exit(main())
