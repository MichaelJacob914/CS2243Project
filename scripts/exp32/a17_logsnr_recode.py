"""A17: are A14's per-model offsets just three noise schedules seen through one invariant?

A16 showed the window sits at a noise level, not at a chain fraction (log entry 2026-12-26 06:15). A14 had
found that the half-gain FRACTION decomposes additively into a model term and a task term. If the model term
is only the schedule each model ships, then re-expressing every A14 cell in log-SNR -- the one quantity all
three parameterizations share -- should shrink it.

Schedules, read from the code that produced the cells (not assumed):
  DiT-XL/2 and ADM  diffusers DDIMScheduler, linear betas 1e-4 .. 0.02 over 1000 train steps, K = 20 leading
                    spacing (t = 950, 900, ..., 0); log-SNR = log(abar / (1 - abar)).      [IDENTICAL schedules]
  SD3.5-Medium      rectified flow, sigma = 3 u / (1 + 2 u) over K = 20 linearly spaced u; x = (1-s) x0 + s eps,
                    so log-SNR = 2 log((1 - sigma) / sigma).

A cell's half-gain fraction is mapped to a log-SNR by linear interpolation in the step index. Stdlib only.
"""
from math import log

K = 20

CELLS = {  # model -> task -> half-gain fraction (A14, 2026-12-25, n = 100 per cell)
    "DiT-XL/2":    {"box": .439, "sr4": .444, "deblur": .445, "hps": .542, "pickscore": .675, "aesthetic": .817},
    "SD3.5-M":     {"hps": .331, "pickscore": .431, "aesthetic": .528},
    "ADM cond":    {"box": .279, "sr4": .284, "deblur": .286},
    "ADM uncond":  {"box": .285, "sr4": .286, "deblur": .286, "hps": .306, "pickscore": .431, "aesthetic": .534},
}
VP = ("DiT-XL/2", "ADM cond", "ADM uncond")


def vp_logsnr():
    """log-SNR at each of the K sampled timesteps of the linear VP schedule, in sampling order."""
    abar, out = 1.0, []
    cum = []
    for t in range(1000):
        abar *= 1.0 - (1e-4 + (0.02 - 1e-4) * t / 999)
        cum.append(abar)
    for t in [950 - 50 * j for j in range(K)]:
        a = cum[t]
        out.append(log(a / (1.0 - a)))
    return out


def flow_logsnr(shift=3.0):
    out = []
    for i in range(K):
        u = 1.0 + (0.001 - 1.0) * i / (K - 1)
        s = min(shift * u / (1 + (shift - 1) * u), 1.0 - 1e-9)  # sigma = 1 at the first step: log-SNR is -inf
        out.append(2 * log((1 - s) / s))
    return out


def at(curve, f):
    """Linear interpolation in the step index. Every A14 cell has f >= 0.26, so index 0 -- where the flow
    schedule's log-SNR diverges -- is never reached."""
    x = f * K
    assert x >= 1.0, f"cell at fraction {f} would interpolate from the first step"
    i = min(int(x), K - 1)
    j = min(i + 1, K - 1)
    return curve[i] + (curve[j] - curve[i]) * (x - i)


def additive_fit(data, sweeps=200):
    """f[model][task] ~ mu + a[model] + b[task], alternating means over the present cells."""
    models, tasks = list(data), sorted({t for d in data.values() for t in d})
    mu = sum(v for d in data.values() for v in d.values()) / sum(len(d) for d in data.values())
    a = {m: 0.0 for m in models}
    b = {t: 0.0 for t in tasks}
    for _ in range(sweeps):
        for m in models:
            a[m] = sum(data[m][t] - mu - b[t] for t in data[m]) / len(data[m])
        for t in tasks:
            cells = [(m, data[m][t]) for m in models if t in data[m]]
            b[t] = sum(v - mu - a[m] for m, v in cells) / len(cells)
    resid = [data[m][t] - (mu + a[m] + b[t]) for m in data for t in data[m]]
    rms = (sum(r * r for r in resid) / len(resid)) ** .5
    return mu, a, b, rms, max(abs(r) for r in resid)


def report(name, data, unit):
    mu, a, b, rms, mx = additive_fit(data)
    spread = lambda d: max(d.values()) - min(d.values())
    print(f"\n-- {name} ({unit})")
    print(f"   mu {mu:+.3f}   model offsets: " + "  ".join(f"{m} {v:+.3f}" for m, v in a.items()))
    print(f"   task effects: " + "  ".join(f"{t} {v:+.3f}" for t, v in sorted(b.items())))
    print(f"   model spread {spread(a):.3f}   task spread {spread(b):.3f}   "
          f"ratio model/task {spread(a) / spread(b):.2f}   residual rms {rms:.3f} (max {mx:.3f})")
    return spread(a), spread(b)


def main():
    vp, flow = vp_logsnr(), flow_logsnr()
    snr = {m: {t: at(vp if m in VP else flow, f) for t, f in d.items()} for m, d in CELLS.items()}
    print("Half-gain of each A14 cell, as a chain fraction and as a log-SNR")
    for m in CELLS:
        print(f"  {m:<12} " + "  ".join(f"{t}:{CELLS[m][t]:.3f}/{snr[m][t]:+.2f}" for t in sorted(CELLS[m])))
    ms_f, ts_f = report("A14 as published", CELLS, "chain fraction")
    ms_s, ts_s = report("A14 re-expressed", snr, "log-SNR (nats)")
    print(f"\nModel term relative to task term: {ms_f / ts_f:.2f} in chain fraction, "
          f"{ms_s / ts_s:.2f} in log-SNR.")


if __name__ == "__main__":
    main()
