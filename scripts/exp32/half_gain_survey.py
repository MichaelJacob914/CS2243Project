"""A14: the best-of-8 half-gain fraction for every (model, task) cell in the exp32 benchmark.

A10 (step count), A11 (state dimension) and A12 (conditioning) each perturbed the CHAIN and found the half-gain
fraction nearly unmoved. This lays the benchmark out the other way, by model and by task, to measure which of the
two the fraction actually tracks: it prints the range across tasks within each model and the range across models
within each task, which is the comparison prediction A14 is scored on.

Only cells at the benchmark's own K = 20 schedule are included; the A10 step-count variants and the A11
resolution variants are the subject of their own tables and would double-count models here. Stdlib only.
"""
import os
import sys
from statistics import mean, median

from bench_tables import E32
from half_gain_bootstrap import half_of, per_item_gains

K = 20
# model label -> (results directory, [(task, metric), ...])
PIXEL = [("sr4", "psnr"), ("deblur", "psnr"), ("box", "psnr")]
REWARD = [("pickscore", "r_pickscore"), ("aesthetic", "r_aesthetic"), ("hps", "r_hps")]
MODELS = {
    "DiT-XL/2 256": [(f"{E32}/runs/dit_t2i", REWARD), (f"{E32}/runs/dit_inverse", PIXEL)],
    "SD3.5-M 512": [(f"{E32}/runs/sd35_t2i", REWARD)],
    "ADM 256 cond": [(f"{E32}/runs/adm_t2i", REWARD), (f"{E32}/runs/adm_inverse", PIXEL)],
    "ADM 256 uncond": [(f"{E32}/runs/admu_t2i", REWARD), (f"{E32}/runs/admu_inverse", PIXEL)],
}


def survey():
    """(model, task) -> half-gain fraction, for every cell that has best-of-8 rows."""
    out = {}
    for model, parts in MODELS.items():
        for d, tasks in parts:
            if not os.path.isdir(d):
                continue
            for task, metric in tasks:
                gains = per_item_gains(d, task, metric)
                if not gains:
                    continue
                h = half_of(sorted(gains), gains)
                if h is not None:
                    out[(model, task)] = h / K
    return out


def spread(groups):
    """label -> {key: value} mapping to label -> (range, n); ranges over groups with at least two cells."""
    return {g: (max(v.values()) - min(v.values()), len(v)) for g, v in groups.items() if len(v) > 1}


def additive_fit(data):
    """Least-squares fit of f(model, task) = mu + a[model] + b[task] by alternating means (the design has
    missing cells, so the balanced closed form does not apply). Returns (mu, a, b)."""
    models = sorted({m for m, _ in data})
    tasks = sorted({t for _, t in data})
    mu = mean(data.values())
    b = {t: 0.0 for t in tasks}
    for _ in range(200):
        a = {m: mean(data[(m, t)] - mu - b[t] for t in tasks if (m, t) in data) for m in models}
        b = {t: mean(data[(m, t)] - mu - a[m] for m in models if (m, t) in data) for t in tasks}
    return mu, a, b


def leave_one_out(data):
    """Mean and max |error| when each cell is predicted from the additive fit to all the others, next to the
    same for a grand-mean-only predictor. Cells whose model or task has no other cell are skipped."""
    errs, base = [], []
    for key in data:
        rest = {k: v for k, v in data.items() if k != key}
        if not any(k[0] == key[0] for k in rest) or not any(k[1] == key[1] for k in rest):
            continue
        mu, a, b = additive_fit(rest)
        errs.append(abs(data[key] - (mu + a[key[0]] + b[key[1]])))
        base.append(abs(data[key] - mean(rest.values())))
    return errs, base


def main():
    cells = survey()
    tasks = sorted({t for _, t in cells})
    print(f"best-of-8 half-gain fraction (k/K, K = {K}), one cell per model and task\n")
    print(f"{'model':>16} " + " ".join(f"{t:>10}" for t in tasks))
    by_model = {}
    for model in MODELS:
        row = {t: cells[(model, t)] for t in tasks if (model, t) in cells}
        if not row:
            continue
        by_model[model] = row
        print(f"{model:>16} " + " ".join(f"{row[t]:>10.3f}" if t in row else f"{'-':>10}" for t in tasks))

    by_task = {t: {m: cells[(m, t)] for m in by_model if (m, t) in cells} for t in tasks}
    mr, tr = spread(by_model), spread(by_task)
    print("\nrange ACROSS TASKS within a model:")
    for m, (r, n) in sorted(mr.items(), key=lambda kv: -kv[1][0]):
        print(f"{m:>16}  {r:.3f}  ({n} tasks)")
    print("\nrange ACROSS MODELS within a task:")
    for t, (r, n) in sorted(tr.items(), key=lambda kv: -kv[1][0]):
        print(f"{t:>16}  {r:.3f}  ({n} models)")
    if mr and tr:
        a, b = median(r for r, _ in mr.values()), median(r for r, _ in tr.values())
        print(f"\nmedian within-model range across tasks  {a:.3f}")
        print(f"median within-task range across models  {b:.3f}")
        print(f"ratio {a / b:.2f}  (A14 predicted >= 1.5 in favour of the task)")

    mu, am, bt = additive_fit(cells)
    res = {k: v - (mu + am[k[0]] + bt[k[1]]) for k, v in cells.items()}
    print(f"\nadditive fit  f = mu + a[model] + b[task],  mu = {mu:.3f}")
    print("  model offsets " + ", ".join(f"{m} {am[m]:+.3f}" for m in sorted(am, key=am.get)))
    print("  task effects  " + ", ".join(f"{t} {bt[t]:+.3f}" for t in sorted(bt, key=bt.get)))
    print(f"  residuals: rms {(sum(r * r for r in res.values()) / len(res)) ** .5:.3f}, "
          f"max {max(abs(r) for r in res.values()):.3f}")
    errs, base = leave_one_out(cells)
    print(f"  leave-one-cell-out ({len(errs)} cells): additive mean |err| {mean(errs):.3f} (max {max(errs):.3f}) "
          f"vs grand mean {mean(base):.3f} (max {max(base):.3f})")


if __name__ == "__main__":
    sys.exit(main())
