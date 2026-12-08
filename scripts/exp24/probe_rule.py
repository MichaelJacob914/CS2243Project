"""exp24: a two-probe rule for the select step that does not need to know whether the energy can be exploited.

Probe (steered rollouts on PROBE episodes only): at N = 16, run select at k0 and at push-cal's step. If k0 is at least
as good, treat the energy as aligned and use k0 at every N; otherwise use push-cal (exp22: the k whose open-loop push
of the selected candidate is closest to the policy's calibrated D*). Scored on the remaining episodes, against
push-cal alone, k0 alone and the oracle best k, for both the attractor-only energy (exp21 / exp24 held-out runs) and
the collision-aware energy (exp24 aligned runs), plus a prospective test on obstacle margin .02 and a new-noise-seed
replicate. The cost of the probe is 2 conditions x len(PROBE) episodes.
    python scripts/exp24/probe_rule.py [--probe 50]"""

import argparse
import collections
import csv
import glob
import re

import numpy as np

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
D_STAR = {"avoid_m1": 2.014e-3, "avoid_m2": 2.658e-3, "avoid_m3": 1.835e-3}  # exp22 per-policy calibration
CELLS = [  # (energy, policy, gap, run-dir globs with b<k>:<N> rows, estimates.csv)
    ("attractor", "avoid_m1", 5, [f"{S}/exp21/avoid/select", f"{S}/exp21/avoid/m5/select*"],
     f"{S}/exp22/est/avoid_m1/estimates.csv"),
    ("attractor", "avoid_m1", 6, [f"{S}/exp21/avoid/m6/select*"], f"{S}/exp22/est/avoid_m1/estimates.csv"),
    ("attractor", "avoid_m2", 5, [f"{S}/exp21/avoid/m2/m5/select"], f"{S}/exp22/est/avoid_m2/estimates.csv"),
    ("attractor", "avoid_m2", 7, [f"{S}/exp24/heldout/m2/m7/select"], f"{S}/exp22/est/avoid_m2/estimates.csv"),
    ("attractor", "avoid_m3", 5, [f"{S}/exp21/avoid/m3/m5/select"], f"{S}/exp22/est/avoid_m3/estimates.csv"),
    ("attractor", "avoid_m3", 8, [f"{S}/exp24/heldout/m3/m8/select"], f"{S}/exp22/est/avoid_m3/estimates.csv"),
    ("aligned", "avoid_m1", 5, [f"{S}/exp22/obstacle_nscan/m04_g5"], f"{S}/exp24/est_aligned/avoid_m1/estimates.csv"),
    ("aligned", "avoid_m1", 6, [f"{S}/exp24/aligned/m1/m6_margin0.04"], f"{S}/exp24/est_aligned/avoid_m1/estimates.csv"),
    ("aligned", "avoid_m2", 5, [f"{S}/exp24/aligned/m2/m5_margin0.04"], f"{S}/exp24/est_aligned/avoid_m2/estimates.csv"),
    ("aligned", "avoid_m2", 7, [f"{S}/exp24/aligned/m2/m7_margin0.04"], f"{S}/exp24/est_aligned/avoid_m2/estimates.csv"),
    ("aligned", "avoid_m3", 5, [f"{S}/exp24/heldout_obst/m3/m5_margin0.04"],
     f"{S}/exp24/est_aligned/avoid_m3/estimates.csv"),
    ("aligned", "avoid_m3", 8, [f"{S}/exp24/heldout_obst/m3/m8_margin0.04"],
     f"{S}/exp24/est_aligned/avoid_m3/estimates.csv"),
]
for pol, gap in [("avoid_m1", 5), ("avoid_m1", 6), ("avoid_m2", 5), ("avoid_m2", 7), ("avoid_m3", 5), ("avoid_m3", 8)]:
    # prospective test: an energy the rule was not built on (obstacle margin .02)
    CELLS.append(("margin .02", pol, gap, [f"{S}/exp24/margin02/{pol[-2:]}/m{gap}"],
                  f"{S}/exp24/est_margin02/{pol}/estimates.csv"))
for pol, gap in [("avoid_m1", 5), ("avoid_m1", 6), ("avoid_m2", 5), ("avoid_m2", 7), ("avoid_m3", 5), ("avoid_m3", 8)]:
    # replicate on a new noise stream (--seed 1); open-loop estimates from the seed-0 runs of the same energy
    CELLS.append(("seed1 attractor", pol, gap, [f"{S}/exp24/seed1/{pol[-2:]}/m{gap}_attractor"],
                  f"{S}/exp22/est/{pol}/estimates.csv"))
    CELLS.append(("seed1 aligned", pol, gap, [f"{S}/exp24/seed1/{pol[-2:]}/m{gap}_aligned"],
                  f"{S}/exp24/est_aligned/{pol}/estimates.csv"))

for pol, gap in [("avoid_m1", 5), ("avoid_m1", 6), ("avoid_m2", 5), ("avoid_m2", 7), ("avoid_m3", 5), ("avoid_m3", 8)]:
    # exp27 prospective test: a learned energy (base-policy MC critic, beta 0) the rule was not built on
    CELLS.append(("MC critic", pol, gap, [f"{S}/exp27/{pol[-2:]}_g{gap}/b0/select"],
                  f"{S}/exp27/est/{pol}_g{gap}/estimates.csv"))


def episodes(globs):
    """(N, k) -> {episode id: target reached} over b<k>:<N> rows (first occurrence wins)."""
    out = collections.defaultdict(dict)
    for d in sorted(d for g in globs for d in glob.glob(g)):
        for r in csv.DictReader(open(f"{d}/episodes.csv")):
            if m := re.fullmatch(r"b(\d+):(\d+)", r["condition"]):
                out[int(m[2]), int(m[1])].setdefault(int(r["episode"]), int(r["target_mode"]))
    return out


def bootstrap(cells, probe, n_boot, seed=0):
    """95% intervals of each rule's mean regret and of the probe rule's difference to the other rules, per energy,
    resampling episodes with replacement (probe and held-out episodes separately, one resample shared by every
    condition of a cell, so the comparisons stay paired). cells: (energy, M (len(ns), 8, E) target-reached with NaN
    where a condition was not run, ns, pc {n: k}) per cell."""
    rng = np.random.default_rng(seed)
    out = collections.defaultdict(lambda: collections.defaultdict(list))
    for _ in range(n_boot):
        acc = collections.defaultdict(lambda: collections.defaultdict(list))
        for energy, M, ns, pc in cells:
            E = M.shape[2]
            ps, hs = rng.integers(0, probe, probe), rng.integers(probe, E, E - probe)
            i16 = ns.index(16)
            aligned = np.nanmean(M[i16, 0, ps]) >= np.nanmean(M[i16, pc[16], ps])
            truth = np.nanmean(M[:, :, hs], axis=2)  # (len(ns), 8), NaN where not run
            for i, n in enumerate(ns):
                best = np.nanmax(truth[i])
                for name, k in (("k0", 0), ("push-cal", pc[n]), ("probe", 0 if aligned else pc[n])):
                    acc[energy][name].append(best - truth[i, k])
        for energy, d in acc.items():
            for name, v in d.items():
                out[energy][name].append(np.mean(v))
    for energy, d in out.items():
        ci = lambda v: f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"  # noqa: E731
        pr = np.array(d["probe"])
        print(f"{energy}: 95% CI of mean regret: " + ", ".join(f"{n} {ci(v)}" for n, v in d.items())
              + f"; probe - k0 {ci(pr - np.array(d['k0']))}, probe - push-cal {ci(pr - np.array(d['push-cal']))}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe", type=int, default=50, help="probe episodes 0..probe-1; scored on the rest")
    p.add_argument("--boot", type=int, default=0, help="bootstrap resamples for confidence intervals (0 = none)")
    p.add_argument("--max_n", type=int, default=16, help="largest N scored (the frozen rule: 16)")
    p.add_argument("--energies", nargs="*", default=None, help="only these energy labels (default: all)")
    a = p.parse_args()
    boot_cells = []
    regret = collections.defaultdict(lambda: collections.defaultdict(list))
    for energy, pol, gap, globs, est_path in CELLS:
        if a.energies and energy not in a.energies:
            continue
        eps = episodes(globs)
        push = collections.defaultdict(dict)
        for r in csv.DictReader(open(est_path)):
            if int(r["mode"]) == gap:
                push[int(r["N"])][int(r["k"])] = float(r["push"])
        rate = lambda n, k, held: np.mean([v for e, v in eps[n, k].items() if (e >= a.probe) == held])  # noqa: E731
        ns = sorted(n for n in {n for n, _ in eps} if n in push and n <= a.max_n)
        pc = {n: min(push[n], key=lambda k: abs(push[n][k] - D_STAR[pol])) for n in ns}
        aligned = rate(16, 0, False) >= rate(16, pc[16], False)
        n_eps = 1 + max(e for v in eps.values() for e in v)
        M = np.full((len(ns), 8, n_eps), np.nan)
        for i, n in enumerate(ns):
            for k in range(8):
                for e, v in eps.get((n, k), {}).items():
                    M[i, k, e] = v
        boot_cells.append((energy, M, ns, pc))
        picks = []
        for n in ns:
            ks = [k for k in range(8) if (n, k) in eps]
            truth = {k: rate(n, k, True) for k in ks}
            best = max(truth.values())
            rule = {"oracle": max(truth, key=truth.get), "k0": 0, "push-cal": pc[n], "probe": 0 if aligned else pc[n]}
            for name, k in rule.items():
                regret[energy][name].append(best - truth[k])
            picks.append(f"N{n}: best k{rule['oracle']} probe k{rule['probe']}")
        print(f"{energy:>9} {pol} g{gap}: probe says {'aligned -> k0' if aligned else 'exploitable -> push-cal'}; "
              + "; ".join(picks))
    for energy, d in regret.items():
        print(f"{energy}: mean regret on held-out episodes over {len(d['k0'])} (cell, N): "
              + ", ".join(f"{name} {np.mean(v):.3f}" for name, v in d.items() if name != "oracle"))
    if a.boot:
        bootstrap(boot_cells, a.probe, a.boot)


if __name__ == "__main__":
    main()
