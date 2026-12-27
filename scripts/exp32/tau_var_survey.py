"""A15: is the objective term of A14's decomposition explained by when the objective's variance resolves?

For every (model, task) cell of half_gain_survey, computes tau_var -- the chain fraction at which the reward's
conditional variance has halved -- next to the best-of-8 half-gain fraction, and their rank correlation.

rho_cond(k) = 1 - E_items[Var(E | x_k)] / E_items[Var(E | x_0)] from the 8 candidate energies stored in each
bon-8 row (the same quantity summarize.py writes to resolved_variance.txt). tau_var interpolates the first
crossing of 0.5, so it is on the same footing as the half-gain point rather than being snapped to a grid step.
Stdlib only.
"""
import os
import sys
from statistics import mean

from a11_tau_var import rho_cond
from bench_tables import E32
from half_gain_survey import K, MODELS, survey


def first_crossing(curve, level=0.5):
    """Interpolated first k at which curve >= level, or None. curve: {k: value}."""
    ks = sorted(curve)
    for a, b in zip(ks, ks[1:]):
        if curve[a] < level <= curve[b]:
            w = (level - curve[a]) / (curve[b] - curve[a])
            return a + w * (b - a)
    return ks[0] if curve[ks[0]] >= level else None


def spearman(xs, ys):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):           # average ranks within ties
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for t in range(i, j + 1):
                r[order[t]] = (i + j) / 2 + 1
            i = j + 1
        return r
    rx, ry = ranks(xs), ranks(ys)
    mx, my = mean(rx), mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** .5
    return num / den if den else float("nan")


def tau_survey():
    """(model, task) -> tau_var as a chain fraction."""
    out = {}
    for model, parts in MODELS.items():
        for d, tasks in parts:
            if not os.path.isdir(d):
                continue
            for task, _ in tasks:
                rho, _, n = rho_cond(d, task)
                if not rho:
                    continue
                t = first_crossing(rho)
                if t is not None:
                    out[(model, task)] = t / K
    return out


def main():
    half, tau = survey(), tau_survey()
    shared = sorted(set(half) & set(tau))
    print(f"A15: half-gain fraction against tau_var (both as chain fractions), {len(shared)} cells\n")
    print(f"{'model':>16} {'task':>10} {'half-gain':>10} {'tau_var':>9}")
    for key in shared:
        print(f"{key[0]:>16} {key[1]:>10} {half[key]:>10.3f} {tau[key]:>9.3f}")
    rho = spearman([half[k] for k in shared], [tau[k] for k in shared])
    print(f"\nSpearman(half-gain, tau_var) = {rho:.3f}   (A15 predicted >= 0.70; < 0.40 falsifies)")

    print("\nordering within each model (cells sorted by half-gain; tau_var alongside):")
    for model in MODELS:
        row = [(t, half[(model, t)], tau[(model, t)]) for (m, t) in shared if m == model]
        if len(row) < 2:
            continue
        row.sort(key=lambda r: r[1])
        agree = all(a[2] <= b[2] for a, b in zip(row, row[1:]))
        print(f"{model:>16}  " + "  ".join(f"{t}({h:.2f}/{v:.2f})" for t, h, v in row) +
              f"   tau_var order {'MATCHES' if agree else 'DIFFERS'}")


if __name__ == "__main__":
    sys.exit(main())
