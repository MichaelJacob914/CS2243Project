"""Learning curves of the exp17 runs (deterministic eval success vs env steps), one panel per task / policy, one colour
per steering step k (k0 black), thin lines = seeds, thick = mean over the seeds that reach that step, dashed = base
policy success where measured. Style follows the LIBERO-Plus / FurnitureBench figure.
Usage: python scripts/exp17/plot_curves.py OUT.png"""

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PI05 = "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/adsrl_runs/exp17"
RM = "/n/netscratch/qianqian_lab/Lab/mgjacob/dsrl-robot/adsrl_runs_window/adsrl"
X3 = "libero_object_temp_x0.3"
PRO_BASE = {0: .40, 1: .40, 2: .05, 5: .55, 6: .60, 9: .35}  # e17 screen, pi0.5 base, 20 episodes per task
PRO_NAMES = {0: "alphabet soup", 1: "cream cheese", 2: "salad dressing", 5: "ketchup", 6: "tomato sauce", 9: "milk"}


def det_curve(path):
    """(env_steps, success) of the det evals; a resumed run's repeated steps keep the last row."""
    rows = {}
    for r in csv.DictReader(open(path)):
        if r["mode"] == "det":
            rows[int(float(r["env_steps"]))] = float(r["success"])
    s = sorted(rows)
    return np.array(s, float), np.array([rows[k] for k in s])


def pro_runs(task):
    """{k: [curve per seed]} for one LIBERO-PRO x0.3 task."""
    out = {}
    for name in sorted(os.listdir(PI05)):
        pre = f"pi05_{X3}_t{task}_qf10_k"
        f = os.path.join(PI05, name, "eval_summary.csv")
        if name.startswith(pre) and os.path.exists(f):
            k = int(name[len(pre):].split("_")[0])
            out.setdefault(k, []).append(det_curve(f))
    return started(out)


def rm_runs(env, prefixes):
    """{arm: [curve per seed]}; prefixes: {arm: [run-name prefix, ...]} (seed suffix _s<n> appended by listing)."""
    out = {}
    for arm, pres in prefixes.items():
        for name in sorted(os.listdir(os.path.join(RM, env))):
            f = os.path.join(RM, env, name, "eval_summary.csv")
            if any(name.startswith(p + "_s") for p in pres) and os.path.exists(f):
                out.setdefault(arm, []).append(det_curve(f))
    return started(out)


def started(runs):
    """Drop runs with fewer than 3 det evals (just launched): they would cut every seed mean to step 0."""
    runs = {k: [c for c in v if len(c[0]) >= 3] for k, v in runs.items()}
    return {k: v for k, v in runs.items() if v}


def colour(k):
    if k == 0:
        return "black"
    return plt.cm.viridis(0.08 + 0.84 * (k - 1) / 8)  # k 1..9 dark purple -> yellow-green, as the reference figure


def panel(ax, runs, title, base, xscale, xlabel):
    for k in sorted(runs, key=lambda a: (isinstance(a, str), a)):
        curves = runs[k]
        c = "0.5" if isinstance(k, str) else colour(k)
        for x, y in curves:
            ax.plot(x / xscale, y, color=c, lw=0.8, alpha=0.35)
        grid = np.unique(np.concatenate([x for x, _ in curves]))
        ys = [np.interp(grid, x, y, left=np.nan, right=np.nan) for x, y in curves]
        n = np.sum(~np.isnan(ys), 0)
        keep = n == len(curves)  # mean only where every seed has reached
        mean = np.nanmean(ys, 0)
        lab = (f"step {k}" + (" (DSRL)" if k == 0 else "")) if not isinstance(k, str) else k
        ax.plot(grid[keep] / xscale, mean[keep], color=c, lw=2.6 if k == 0 else 1.8, ls="--" if isinstance(k, str) else "-",
                label=f"{lab}  (n={len(curves)})")
    if base is not None:
        ax.axhline(base, color="0.25", ls=":", lw=1.2)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel)
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="0.93", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="best")


def main():
    fig, axes = plt.subplots(3, 3, figsize=(13, 11.5), sharey=True)
    for ax, t in zip(axes[:2].ravel(), PRO_BASE):
        panel(ax, pro_runs(t), f"LIBERO-PRO object x0.3, task {t}\n({PRO_NAMES[t]}, π0.5)", PRO_BASE[t], 1e3, "env steps (k)")
    panel(axes[2, 0], rm_runs("avoiding-m5", {0: ["fixed_k0"], 3: ["fixed_k3"], 6: ["fixed_k6"], "adaptive": ["adaptive_rho0.5"]}),
          "D3IL Avoid (gap 0.8)\n(base not measured)", None, 1e3, "env steps (k)")
    panel(axes[2, 1], rm_runs("dp", {0: ["transport_mh_transformer_K8_fixed_k0"], 2: ["transport_mh_transformer_K8_fixed_k2"]}),
          "robomimic transport_mh (gap 2.9)\n(Diffusion Policy transformer; base not measured)", None, 1e6, "env steps (M)")
    panel(axes[2, 2], rm_runs("transport", {0: ["transport_td20_fixed_k0", "td20_fixed_k0"], 8: ["transport_td20_fixed_k8", "td20_fixed_k8"]}),
          "robomimic transport (gap 6.1)\n(DPPO mlp td20)", .17, 1e6, "env steps (M)")
    for ax in axes[:, 0]:
        ax.set_ylabel("deterministic success")
    fig.text(0.01, 0.005, "runs with < 3 evals (just started) omitted; thin: seeds; thick: mean over seeds (drawn where every seed has reached); dotted: base policy "
             "(LIBERO-PRO: 20-episode screen).\nWindow step: tasks 0/5/9 k5, task 2 k7, task 1 k6, task 6 k6.", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(sys.argv[1], dpi=150)
    print("saved", sys.argv[1])


if __name__ == "__main__":
    main()
