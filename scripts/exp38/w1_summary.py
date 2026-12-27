"""exp38 W1: the shift test, all tasks, with a state bootstrap (stdlib only, login-node safe).

For each task: control authority O(k) on the policy's own uniform grid (shift 1) and on the shifted grid
(shift 3), the noise level t where O crosses .5 on each, and the shift's effect
    delta = t(shift 3) - t(shift 1),
bootstrapped over the states both probes share (the same states by construction). The two hypotheses are
    H_noise:    delta = 0            (the window is a noise level)
    H_fraction: delta = t_frac - t_1 (the window is a chain fraction, read on the shifted grid)
so delta's interval against those two numbers is the test. Pooled = the mean over tasks per replicate.

    python3 scripts/exp38/w1_summary.py [col]       (col: vz = executed chunk (default), vz_all = whole chunk)
"""
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from factor_summary import ROOT, crossing, load, times  # noqa: E402

TASKS = ["PickPlaceToasterToCounter", "CoffeeSetupMug", "OpenStandMixerHead", "TurnOnElectricKettle",
         "PickPlaceCounterToStove"]
K, SHIFT, N_BOOT = 10, 3.0, 2000


def curve(v, states, K):
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    return [mean([mean(v[s][k]) / mean(v[s][0]) for s in states]) for k in range(K)]


def main(col="vz"):
    t1, t3 = times(K, 1.0), times(K, SHIFT)
    fr = [k / K for k in range(K)]
    rng = random.Random(0)
    deltas, rows = {}, []
    for task in TASKS:
        try:
            a = load(os.path.join(ROOT, f"authority_{task}", "authority.csv"), col)
            b = load(os.path.join(ROOT, f"authority_shift3_{task}", "authority.csv"), col)
        except (FileNotFoundError, KeyError):
            print(f"{task}: no {col} on both grids, skipped")
            continue
        a = {s: ks for s, ks in a.items() if len(ks) == K}
        b = {s: ks for s, ks in b.items() if len(ks) == K}
        states = sorted(set(a) & set(b))
        m1, m3 = crossing(t1, curve(a, states, K)), crossing(t3, curve(b, states, K))
        f1 = crossing(fr, curve(a, states, K))
        pred_frac = SHIFT * (1 - f1) / (1 + (SHIFT - 1) * (1 - f1))
        d = [crossing(t3, curve(b, r, K)) - crossing(t1, curve(a, r, K))
             for r in ([rng.choice(states) for _ in states] for _ in range(N_BOOT))]
        d.sort()
        lo, hi = d[int(.025 * N_BOOT)], d[int(.975 * N_BOOT)]
        deltas[task] = d
        rows.append((task, len(states), m1, m3, m3 - m1, lo, hi, pred_frac - m1))
        print(f"{task:28s} n={len(states):3d}  t1 {m1:.3f}  t3 {m3:.3f}  delta {m3 - m1:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]  H_fraction needs {pred_frac - m1:+.3f}")
    if len(deltas) > 1:
        pooled = sorted(sum(x) / len(x) for x in zip(*[deltas[t] for t in deltas]))
        mid = sum(r[4] for r in rows) / len(rows)
        need = sum(r[7] for r in rows) / len(rows)
        print(f"\npooled over {len(rows)} tasks ({col}): delta {mid:+.3f} "
              f"[{pooled[int(.025 * N_BOOT)]:+.3f}, {pooled[int(.975 * N_BOOT)]:+.3f}]; "
              f"H_noise predicts +0.000, H_fraction {need:+.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
