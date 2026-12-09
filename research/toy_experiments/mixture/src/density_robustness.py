"""Repeat only the calibration side of the frozen prefix-KDE comparison."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from compare import read
from kernel import CFG, ROOT, model, trace
from law import Law
from study import save
from timing_predictors import PHI0, density_at_zero

SIZES = (256, 512, 1024, 4096)
SEEDS = range(31000, 31020)


def evaluate():
    cases = defaultdict(list)
    for row in read("timing_curves"):
        cases[row["model"], int(row["K"]), row["units"], row["radius"]].append(row)
    models = {(name, K): model(Law(*params), K)
              for name, params in CFG["models"].items() for K in CFG["steps"]}
    results = []
    for seed in SEEDS:
        z = np.random.default_rng(seed).normal(size=max(SIZES))
        estimates = {}
        for key, mod in models.items():
            states = trace(mod, z)[:-1]
            for n in SIZES:
                estimates[*key, n] = density_at_zero(states[:, :n])
        for (name, K, units, radius), curve in cases.items():
            assert [r["k"] for r in curve] == list(range(K))
            density = PHI0 / np.array([r["J"] for r in curve])
            reach = np.array([r["h"] for r in curve])
            gain = np.array([r["exact"] for r in curve])
            for cap in (False, True):
                allowed = np.array([k for k, r in enumerate(curve)
                                    if not cap or r["feasible"] == "True"])
                best = allowed[np.argmax(gain[allowed])]
                local = allowed[np.argmax((density * reach)[allowed])]
                for n in SIZES:
                    kde = estimates[name, K, n]
                    k = allowed[np.argmax((kde * reach)[allowed])]
                    results.append(dict(seed=seed, n=n, model=name, K=K, units=units,
                        radius=radius, unit_cap=cap, k=k, k_local=local, k_oracle=best,
                        gain=gain[k], oracle_gain=gain[best], regret=gain[best]-gain[k],
                        local_regret=gain[best]-gain[local], density_at_pick=kde[k],
                        true_density_at_pick=density[k],
                        density_mape=np.mean(np.abs(kde[allowed]/density[allowed]-1))))
    return results


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        budget = "small" if r["radius"] in CFG["radii"] else "stress"
        groups[r["n"], r["unit_cap"], budget][r["seed"]].append(r)
    summary = []
    for (n, cap, budget), seeds in sorted(groups.items()):
        accuracy, regret, errors, worst = [], [], [], []
        for cases in seeds.values():
            accuracy.append(np.mean([r["k"] == r["k_oracle"] for r in cases]))
            losses = [r["regret"] for r in cases]
            regret.append(np.mean(losses))
            worst.append(max(losses))
            errors.append(np.mean([r["density_mape"] for r in cases]))
        row = dict(n=n, unit_cap=cap, budget=budget, seeds=len(seeds),
                   cases_per_seed=len(cases), worst_case_regret=max(worst),
                   mean_density_mape=np.mean(errors))
        for key, values in (("accuracy", accuracy), ("regret", regret)):
            row.update({key+"_mean": np.mean(values), key+"_sd": np.std(values, ddof=1),
                        key+"_min": min(values), key+"_max": max(values)})
        summary.append(row)
    return summary


def plot(summary):
    small = [r for r in summary if not r["unit_cap"] and r["budget"] == "small"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.2), layout="constrained")
    for ax, key, ylabel in zip(axes, ("accuracy", "regret"),
                               ("Exact-step accuracy (%)", "Mean reward regret (pp)")):
        for stat in ("min", "max"):
            ax.plot(SIZES, [100*r[key+"_"+stat] for r in small], color="C0", alpha=.22)
        ax.fill_between(SIZES, [100*r[key+"_min"] for r in small],
                        [100*r[key+"_max"] for r in small], alpha=.15, label="Seed range")
        ax.plot(SIZES, [100*r[key+"_mean"] for r in small], "o-", label="Seed mean")
        ax.set(xscale="log", xlabel="Calibration trajectories", ylabel=ylabel)
        ax.set_xticks(SIZES, labels=[str(n) for n in SIZES])
        ax.minorticks_off()
    axes[0].legend(fontsize=8)
    fig.suptitle("24 small-budget cases per seed · uncapped")
    fig.savefig(ROOT/"figures"/"density_robustness.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows = evaluate()
    summary = summarize(rows)
    save("density_robustness", rows)
    save("density_robustness_summary", summary)
    plot(summary)

