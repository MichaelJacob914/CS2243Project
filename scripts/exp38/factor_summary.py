"""exp38 factor probes F1 / F2 / W1: control authority O(k) = vz(k) / vz(0) per probe variant, against the noise
level t at which z enters (openpi: t = 1 noise -> 0 data), on the states common to all given variants, and the t
where O crosses 0.5 (linear interpolation). Login-node safe (stdlib only).
    python3 scripts/exp38/factor_summary.py <task> [col]   (col: vz = executed 5 steps, vz_all = whole chunk)

W1: a variant with shift != 1 samples on a non-uniform grid, t_j = s u / (1 + (s - 1) u), u = 1 - j / K. Changing
only K leaves t = 1 - k / K, so "the window is a noise level" and "the window is a chain fraction" predict the same
thing; the shifted grid separates them, and the verdict block at the end applies the decision rule written in
exp_38_pi05_robocasa_2026-12-21.md (2026-12-26 12:10)."""
import csv
import os
import sys
from collections import defaultdict

ROOT = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa/exp38"
VARIANTS = [("K10", "authority_{t}", 10, 1.0), ("K5", "authority_K5_{t}", 5, 1.0),
            ("K20", "authority_K20_{t}", 20, 1.0), ("K10 no prompt", "authority_noprompt_{t}", 10, 1.0),
            ("K10 shift3", "authority_shift3_{t}", 10, 3.0)]


def times(K, shift):
    """The sampler's time grid, t_j for j = 0 .. K - 1 (adsrl_pi0.sampler.shifted_times, stdlib copy)."""
    return [shift * (1 - j / K) / (1 + (shift - 1) * (1 - j / K)) for j in range(K)]


def crossing(t, o, level=0.5):
    """The t where O first crosses `level`, linearly interpolated between the bracketing steps."""
    return next((t[k - 1] + (o[k - 1] - level) / (o[k - 1] - o[k]) * (t[k] - t[k - 1])
                 for k in range(1, len(o)) if o[k - 1] >= level > o[k]), float("nan"))


def load(path, col):
    v = defaultdict(lambda: defaultdict(list))  # state -> k -> [vz]
    for r in csv.DictReader(open(path)):
        v[(r["seed"], r["chunk"])][int(r["k"])].append(float(r[col]))
    return v


def main(task, col="vz"):
    data = {}
    for name, d, K, shift in VARIANTS:
        p = os.path.join(ROOT, d.format(t=task), "authority.csv")
        if os.path.exists(p):
            v = load(p, col)
            data[name] = (K, shift, {s: ks for s, ks in v.items() if len(ks) == K})
    small = [n for n, (_, _, v) in data.items() if len(v) < 25]  # unfinished probes (< 25 of 30 states): left out
    for n in small:
        print(f"  ({n}: only {len(data.pop(n)[2])} states, left out)")
    common = set.intersection(*[set(v) for _, _, v in data.values()])
    print(f"{task} ({col}): {len(common)} states common to {', '.join(data)}")
    mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
    mids = {}
    for name, (K, shift, v) in data.items():
        o = [mean([mean(v[s][k]) / mean(v[s][0]) for s in common]) for k in range(K)]
        t = times(K, shift)
        mids[name] = (K, shift, crossing(t, o), crossing([k / K for k in range(K)], o))
        vz0 = mean([mean(v[s][0]) for s in common])
        print(f"  {name:14s} vz(0) {vz0:.4f}  t(O=.5) {mids[name][2]:.3f}  O: "
              + " ".join(f"{t_:.2f}:{x:.2f}" for t_, x in zip(t, o)))

    if "K10" in mids and "K10 shift3" in mids:
        t_ref, f_ref = mids["K10"][2], mids["K10"][3]
        got = mids["K10 shift3"][2]
        pred_frac = 3 * (1 - f_ref) / (1 + 2 * (1 - f_ref))  # the same chain fraction, read on the shifted grid
        near = lambda a, b: abs(a - b) <= .10  # noqa: E731
        far = lambda a, b: abs(a - b) > .14  # noqa: E731
        verdict = ("H_noise holds, H_fraction falsified" if near(got, t_ref) and far(got, pred_frac) else
                   "H_fraction holds, H_noise falsified" if near(got, pred_frac) and far(got, t_ref) else
                   "NEITHER: a schedule-dependent drift of %.3f in t" % (got - t_ref))
        print(f"  W1: shift-3 t(O=.5) = {got:.3f}; H_noise predicts {t_ref:.3f}, H_fraction {pred_frac:.3f}"
              f" -> {verdict}")


if __name__ == "__main__":
    main(*sys.argv[1:])
