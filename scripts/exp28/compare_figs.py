"""Comparison figures for the 2026-12-08 discussion: DSRL (exp25) vs base-policy-critic select (exp27 / exp28), and
whether steering at an intermediate denoising step k helps.

Writes into OUT:
  dsrl_vs_select.png     per Avoid cell: base, DSRL's best step at 8k env steps, critic select at the probe rule's step
  dsrl_curves.png        DSRL stochastic success vs env steps, one panel per step k (12 runs each), select as reference
  rollouts.png           env interaction (chunks): one DSRL run vs the critic's data
  intermediate_k.png     select gain vs N: k0 (best-of-N), best fixed intermediate k, last step; 9 settings
  intermediate_regret.png  mean regret over N of those three fixed steps, 9 settings
Inputs: figures/exp27/exp27.csv, figures/exp28/exp28_<task>.csv, exp25 eval_summary.csv files.
    python scripts/exp28/compare_figs.py OUT"""

import collections
import csv
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

DSRL_ROOT = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp25/dsrl/adsrl"
CELLS = ["m1_g5", "m2_g5", "m3_g5", "m1_g6", "m2_g7", "m3_g8"]
# Base success of each cell on exp27's 400 select episodes (logs/exp21/e27-<cell>_0.log, "base" line).
BASE = {"m1_g5": .258, "m2_g5": .212, "m3_g5": .185, "m1_g6": .355, "m2_g7": .500, "m3_g8": .350}
# Step the frozen two-probe rule picks at N=16 for the MC critic (figures/exp27/probe_rule_n16.txt).
PROBE_K16 = {"m1_g5": 5, "m1_g6": 5, "m2_g5": 4, "m2_g7": 3, "m3_g5": 0, "m3_g8": 6}
# Env chunks collected for each policy's critic (exp_27 note, collection line).
CRITIC_CHUNKS = {"m1": 73828, "m2": 80805, "m3": 77470}
ACT_STEPS = 4  # env steps per chunk (cfg/adsrl/avoid_m*.yaml act_steps)

INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
C_BASE, C_DSRL, C_SEL = "#8c8c8c", "#0072B2", "#E69F00"  # gray / blue / orange (Okabe-Ito)
C_K0, C_MID, C_LAST = "#E69F00", "#0072B2", "#CC79A7"  # orange / blue / reddish purple (Okabe-Ito)


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def label(cell):
    return cell.replace("_g", " gap ")


def select_grids():
    """{setting: {(k, N): gain}} for the 6 Avoid cells (MC critic, beta 0) and 3 robomimic tasks (critic, beta 0)."""
    grids = collections.defaultdict(dict)
    for r in csv.DictReader(open("figures/exp27/exp27.csv")):
        if r["beta"] == "0":
            grids[r["cell"]][int(r["k"]), int(r["N"])] = float(r["gain"])
    for t in ("square", "can", "transport"):
        for r in csv.DictReader(open(f"figures/exp28/exp28_{t}.csv")):
            if r["energy"] == "critic b0":
                grids[t][int(r["k"]), int(r["N"])] = float(r["gain"])
    return grids


def dsrl_runs():
    """{(cell, k, seed): {env_steps: stochastic success}} from exp25."""
    runs = {}
    for f in glob.glob(f"{DSRL_ROOT}/avoiding-m*/m*_g*_k*_s*/eval_summary.csv"):
        m = re.fullmatch(r"(m\d_g\d)_k(\d)_s(\d+)", os.path.basename(os.path.dirname(f)))
        st = {}
        for r in csv.DictReader(open(f)):
            if r["mode"] == "stoch":
                st.setdefault(int(r["env_steps"]), float(r["success"]))
        runs[m[1], int(m[2]), int(m[3])] = st
    return runs


def fig_dsrl_vs_select(grids, runs, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    style(ax)
    ax.grid(axis="y", visible=False)
    for i, cell in enumerate(CELLS):
        y = len(CELLS) - 1 - i
        at8k = {k: np.mean([st[8000] for (c, kk, _), st in runs.items() if c == cell and kk == k and 8000 in st])
                for k in (0, 2, 4, 6)}
        kd = max(at8k, key=at8k.get)
        sel = BASE[cell] + grids[cell][PROBE_K16[cell], 16]
        ax.plot([BASE[cell], max(at8k[kd], sel)], [y, y], color=GRID, linewidth=2, zorder=1)
        ax.scatter(BASE[cell], y, s=60, facecolor="white", edgecolor=C_BASE, linewidth=2, zorder=3,
                   label="base policy" if i == 0 else None)
        ax.scatter(at8k[kd], y + 0.13, s=60, marker="s", color=C_DSRL, edgecolor="white", linewidth=1.5, zorder=3,
                   label="DSRL, best step, 8k env steps" if i == 0 else None)
        ax.scatter(sel, y - 0.13, s=75, marker="D", color=C_SEL, edgecolor="white", linewidth=1.5, zorder=3,
                   label="critic select, probe-rule step, N=16" if i == 0 else None)
        ax.text(1.03, y + 0.13, f"{at8k[kd]:.2f} (k{kd})", va="center", fontsize=7.5, color=INK)
        ax.text(1.03, y - 0.13, f"{sel:.2f} (k{PROBE_K16[cell]})", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(CELLS)))
    ax.set_yticklabels([label(c) for c in reversed(CELLS)])
    ax.set_xlim(0, 1.16)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.set_xlabel("success (episode passes the target gap)", fontsize=9, color=INK)
    ax.set_title("Avoid: DSRL vs critic select (no RL)", fontsize=10.5, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=3)
    fig.text(0.01, 0.005, "DSRL: 100 stochastic eval episodes, mean of 2 seeds, step picked in hindsight.\n"
             "Select: 400 episodes, seed 0, step picked by the frozen probe rule (no hindsight).",
             fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(os.path.join(out, "dsrl_vs_select.png"), dpi=170)


def fig_dsrl_curves(grids, runs, out):
    sel = np.mean([BASE[c] + grids[c][PROBE_K16[c], 16] for c in CELLS])
    base = np.mean(list(BASE.values()))
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
    for ax, k in zip(axes, (0, 2, 4, 6)):
        style(ax)
        curves = [st for (c, kk, _), st in runs.items() if kk == k]
        for st in curves:
            xs = sorted(st)
            ax.plot([x / 1000 for x in xs], [st[x] for x in xs], color=C_DSRL, alpha=0.22, linewidth=1)
        grid_x = (0, 8000, 12000, 15008)
        mean = [np.mean([st[x] for st in curves if x in st]) for x in grid_x]
        ax.plot([x / 1000 for x in grid_x], mean, color=C_DSRL, linewidth=2.5, marker="o", markersize=4)
        ax.axhline(sel, color=C_SEL, linewidth=2, linestyle="--")
        ax.axhline(base, color=C_BASE, linewidth=1.2, linestyle=":")
        low = sum(1 for st in curves if 12000 in st and st[12000] < .2)
        n12 = sum(1 for st in curves if 12000 in st)
        ax.set_title(f"DSRL at step k{k}\n{low} of {n12} runs below .2 at 12k", fontsize=8.5, color=INK, loc="left")
        ax.set_xticks([0, 4, 8, 12, 15])
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("success", fontsize=9, color=INK)
    axes[-1].text(15.3, sel, "critic select\n(mean, 6 cells)", fontsize=7, color=INK, va="center")
    axes[-1].text(15.3, base, "base", fontsize=7, color=INK, va="center")
    fig.suptitle("Avoid: DSRL learning curves (thin = one run, 6 cells x 2 seeds; thick = mean) vs training-free select",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.supxlabel("thousand env steps (evaluated at 0, 8k, 12k, 15k; 4 env steps = 1 chunk)",
                  fontsize=8.5, color=INK, y=0.01)
    fig.tight_layout(rect=(0, 0.05, 0.92, 0.97))
    fig.savefig(os.path.join(out, "dsrl_curves.png"), dpi=170)


def fig_rollouts(out):
    # DSRL budgets are env steps; one chunk = ACT_STEPS env steps (cfg/adsrl/avoid_m*.yaml act_steps: 4).
    bars = [("one DSRL run, to 8k env steps\n(one cell, one step k, one seed)", 8000 / ACT_STEPS, C_DSRL),
            ("one DSRL run, to 15k env steps", 15008 / ACT_STEPS, C_DSRL),
            ("DSRL sweep behind the table\n(4 steps x 2 seeds x 15k env steps, per cell)", 4 * 2 * 15008 / ACT_STEPS,
             C_DSRL),
            ("critic training data, per policy\n(shared by all target gaps)", float(np.mean(list(CRITIC_CHUNKS.values()))),
             C_SEL)]
    ratio_lo = np.mean(list(CRITIC_CHUNKS.values())) / (15008 / ACT_STEPS)
    ratio_hi = np.mean(list(CRITIC_CHUNKS.values())) / (8000 / ACT_STEPS)
    ratio_sweep = np.mean(list(CRITIC_CHUNKS.values())) / (4 * 2 * 15008 / ACT_STEPS)
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    style(ax)
    ax.grid(axis="y", visible=False)
    for i, (name, v, c) in enumerate(bars):
        y = len(bars) - 1 - i
        ax.barh(y, v, height=0.5, color=c, edgecolor="white")
        ax.text(v + 1500, y, f"{v / 1000:.1f}k", va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(bars)))
    ax.set_yticklabels([b[0] for b in reversed(bars)], fontsize=7.5)
    ax.set_xlabel("environment interaction (chunks of 4 actions; ~20 per episode)", fontsize=8.5, color=INK)
    ax.set_title(f"Avoid: rollouts used. The critic's data costs ~{ratio_lo:.0f}-{ratio_hi:.0f}x one DSRL run\n"
                 f"(~{ratio_sweep:.1f}x the whole DSRL sweep behind the table)", fontsize=9.5, color=INK, loc="left")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k"))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "rollouts.png"), dpi=170)


def three_steps(g):
    """k0, the fixed intermediate k with the lowest mean regret over N, and the last step, with their regrets."""
    ns = sorted({n for _, n in g})
    ks = sorted(k for k in {k for k, _ in g} if all((k, n) in g for n in ns))  # steps run at every N
    best = {n: max(g[k, n] for k in ks) for n in ns}
    regret = {k: np.mean([best[n] - g[k, n] for n in ns]) for k in ks}
    mid = min((k for k in regret if k not in (ks[0], ks[-1])), key=regret.get)
    return ns, [(ks[0], C_K0, "o"), (mid, C_MID, "s"), (ks[-1], C_LAST, "^")], regret


SETTINGS = [("m1_g5", "Avoid m1 gap 5"), ("m2_g5", "Avoid m2 gap 5"), ("m3_g5", "Avoid m3 gap 5"),
            ("m1_g6", "Avoid m1 gap 6"), ("m2_g7", "Avoid m2 gap 7"), ("m3_g8", "Avoid m3 gap 8"),
            ("square", "robomimic square"), ("can", "robomimic can"), ("transport", "robomimic transport")]


def fig_intermediate(grids, out):
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.6))
    for ax, (key, name) in zip(axes.flat, SETTINGS):
        style(ax)
        g = grids[key]
        ns, steps, _ = three_steps(g)
        for k, c, mk in steps:
            ys = [g[k, n] for n in ns]
            ax.plot(ns, ys, color=c, linewidth=2, marker=mk, markersize=5, markeredgecolor="white")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.set_xlim(ns[0] / 1.3, ns[-1] * 1.3)
        ax.set_title(f"{name}   (mid k{steps[1][0]}, last k{steps[2][0]})", fontsize=8.5, color=INK,
                     loc="left")
    for ax in axes[-1]:
        ax.set_xlabel("candidates N", fontsize=9, color=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("success gain over base", fontsize=9, color=INK)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=2, markeredgecolor="white") for c, m in
               ((C_K0, "o"), (C_MID, "s"), (C_LAST, "^"))]
    fig.legend(handles, ["k0: first step = plain best-of-N", "best fixed intermediate step", "last step"],
               loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Critic select: where to branch. Intermediate steps hold up as N grows; best-of-N (k0) gets exploited",
                 fontsize=10.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig(os.path.join(out, "intermediate_k.png"), dpi=170)


def fig_regret(grids, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    style(ax)
    ax.grid(axis="y", visible=False)
    for i, (key, name) in enumerate(SETTINGS):
        y = len(SETTINGS) - 1 - i
        _, steps, regret = three_steps(grids[key])
        vals = [regret[k] for k, _, _ in steps]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, linewidth=2, zorder=1)
        for (k, c, mk), v in zip(steps, vals):
            ax.scatter(v, y, s=60, marker=mk, color=c, edgecolor="white", linewidth=1.2, zorder=3)
        ax.text(vals[1], y + 0.28, f"k{steps[1][0]}", fontsize=7.5, color=INK, va="center", ha="center")
    ax.set_yticks(range(len(SETTINGS)))
    ax.set_yticklabels([n for _, n in reversed(SETTINGS)], fontsize=8)
    ax.set_xlim(-0.03, 0.7)
    ax.set_xlabel("mean regret over N (success lost vs the best step at each N)", fontsize=8.5, color=INK)
    ax.set_title("A fixed intermediate step loses little at every N; k0 and the last step lose a lot",
                 fontsize=9.5, color=INK, loc="left")
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=7, markeredgecolor="white")
               for c, m in ((C_K0, "o"), (C_MID, "s"), (C_LAST, "^"))]
    ax.legend(handles, ["k0 (best-of-N)", "best fixed intermediate step (labelled)", "last step"],
              fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "intermediate_regret.png"), dpi=170)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    grids, runs = select_grids(), dsrl_runs()
    fig_dsrl_vs_select(grids, runs, out)
    fig_dsrl_curves(grids, runs, out)
    fig_rollouts(out)
    fig_intermediate(grids, out)
    fig_regret(grids, out)
    for key, _ in SETTINGS:
        ns, steps, regret = three_steps(grids[key])
        print(key, " ".join(f"k{k} {regret[k]:.3f}" for k, _, _ in steps))


if __name__ == "__main__":
    main()
