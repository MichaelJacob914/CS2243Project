"""Q6 (is every-step guidance necessary?) from the exp32 image benchmarks, stdlib only.

For each run (model x suite), task and strength lam_rel, the paired mean gain over base (same item, same base noise) of:
  guide1 at every step k (one gradient step, total size lam), its best k and the last k (19);
  guidewin over 4-step windows w0 / w4 / w8 / w12 / w16 (the same total size spread over 4 steps);
  guidewin all (the same total size over all 20 steps, DPS-style).
Gain metric: the steered reward r_<task> for t2i, PSNR (dB) for inverse; a second column gives the prompt-fidelity
side effect (CLIPScore for t2i, LPIPS for inverse; lower LPIPS is better), and d = the mean latent displacement
from the unsteered sample (delta_lat), to compare conditions at matched effective push.

Usage: python3 scripts/exp38/q6_image_table.py [--all_windows] [run dir ...]   (default: every exp32 run with a results CSV)
  --all_windows also lists every guidewin window (e.g. the exp38 G8 windows v2 / w16 / v8 / v12 / h0 / h10 / m4).
"""
import csv
import glob
import os
import sys
from collections import defaultdict

RUNS = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp32_image_bench/runs"


def metric_cols(suite, task):
    return ("psnr", "lpips") if suite == "inverse" else (f"r_{task}", "r_clip")


def summarize(run, all_windows=False):
    rows = []
    for path in sorted(glob.glob(os.path.join(run, "results_shard*.csv"))):
        rows += list(csv.DictReader(open(path)))
    if not rows:
        return
    base = {}
    for r in rows:
        if r["method"] == "base":
            base[(r["task"], r["sample_id"], r["item"])] = r
    gains = defaultdict(lambda: ([], [], []))  # (task, lam, method, cond) -> (main gains, side gains, delta_lat)
    for r in rows:
        if r["method"] not in ("guide1", "guidewin"):
            continue
        b = base.get((r["task"], r["sample_id"], r["item"]))
        m, s = metric_cols(r["suite"], r["task"])
        if b is None or r[m] in ("", None) or b[m] in ("", None):
            continue
        g = gains[(r["task"], r["lam_rel"], r["method"], r["cond"].split("_l")[0])]
        g[0].append(float(r[m]) - float(b[m]))
        g[1].append(float(r[s]) - float(b[s]))
        g[2].append(float(r["delta_lat"]))
    mean = lambda v: sum(v) / len(v)
    tasks = sorted({k[0] for k in gains})
    lams = sorted({k[1] for k in gains}, key=float)
    print(f"\n== {os.path.basename(run)}  (gain over base: main / side)")
    print(f"{'task':<10}{'lam':>5}  {'guide1 best k':>24}  {'guide1 k19':>18}  {'best 4-window':>24}  {'all 20':>18}  n")
    for t in tasks:
        for lam in lams:
            g1 = {c: v for (tt, ll, me, c), v in gains.items() if tt == t and ll == lam and me == "guide1"}
            gw = {c: v for (tt, ll, me, c), v in gains.items() if tt == t and ll == lam and me == "guidewin"}
            if not g1 and not gw:
                continue
            k_best = max(g1, key=lambda c: mean(g1[c][0])) if g1 else None
            w_wins = {c: v for c, v in gw.items() if c != "all"}
            w_best = max(w_wins, key=lambda c: mean(w_wins[c][0])) if w_wins else None
            fmt = lambda v: f"{mean(v[0]):+.3f}/{mean(v[1]):+.3f} d{mean(v[2]):.2f}"
            last = g1.get("k19")
            n = len((g1[k_best] if g1 else gw[next(iter(gw))])[0])
            print(f"{t:<10}{lam:>5}  {(k_best or '-'):>4} {fmt(g1[k_best]) if g1 else '-':>19}  {fmt(last) if last else '-':>18}  "
                  f"{(w_best or '-'):>4} {fmt(w_wins[w_best]) if w_best else '-':>19}  "
                  f"{fmt(gw['all']) if 'all' in gw else '-':>18}  {n}")
            if all_windows:
                for c in sorted(gw):
                    print(f"{'':<10}{'':>5}    window {c:<5} {fmt(gw[c])}  n={len(gw[c][0])}")


def main():
    args = sys.argv[1:]
    all_windows = "--all_windows" in args
    args = [a for a in args if a != "--all_windows"]
    runs = args or sorted(d for d in glob.glob(os.path.join(RUNS, "*")) if not os.path.basename(d).startswith("smoke")
                                  and glob.glob(os.path.join(d, "results_shard*.csv")))
    for run in runs:
        summarize(run, all_windows)


if __name__ == "__main__":
    main()
