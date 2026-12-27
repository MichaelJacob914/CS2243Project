"""exp38 paper figure: DSRL gain vs flow step k, with the noise authority O(k) overlaid, and the pooled U1 scatter.

Panels 1-3 (pi0.5 RoboCasa365, one per task): both curves are fractions of their k = 0 value on one axis:
  - DSRL gain(k) / gain(0): success gain over the pooled unsteered base (300k env steps, mean of the stochastic and
    deterministic finals, n = 100, seed 0), from results/exp38/u1_points.csv (gain_ratio; k = 0 is 1 by definition).
  - O(k) = vz(k) / vz(0): variance of the executed chunk under DSRL's low-frequency noise z at step k, averaged over
    probe states (control_authority.py output, authority_<task>/authority.csv; vz averaged over base noises first).
Panel 4: all 21 U1 points (pi0.5 RoboCasa, pi0.5 LIBERO-Plus, SmolVLA LIBERO-Plus): gain ratio vs O_lowfreq_exec(k).
Writes report/paper/Figures/michael_figures/23_dsrl_window_robocasa.{pdf,png}.
"""
import collections
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AUTH = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa/exp38/authority_{}/authority.csv"
OUT = os.path.join(ROOT, "report/paper/Figures/michael_figures/23_dsrl_window_robocasa")

U1 = os.path.join(ROOT, "results/exp38/u1_points.csv")
TASKS = {"CoffeeSetupMug": ("coffee", 0.27), "PickPlaceToasterToCounter": ("toaster", 0.45),
         "OpenStandMixerHead": ("mixer", 0.31)}  # U1 task name, absolute gain at k = 0
SETTINGS = [(("pi05", "robocasa"), "$\\pi_{0.5}$ RoboCasa"), (("pi05", "liberoplus"), "$\\pi_{0.5}$ LIBERO-Plus"),
            (("smolvla", "liberoplus"), "SmolVLA LIBERO-Plus")]
BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"


def authority(task):
    """O(k) for k = 0..K-1: mean over (seed, chunk) states of vz(k) / vz(0)."""
    vz = collections.defaultdict(list)
    for r in csv.DictReader(open(AUTH.format(task))):
        vz[(r["seed"], r["chunk"], int(r["k"]))].append(float(r["vz"]))
    mean = {key: sum(v) / len(v) for key, v in vz.items()}
    states = sorted({(s, c) for s, c, _ in mean})
    ks = sorted({k for _, _, k in mean})
    return ks, [sum(mean[(s, c, k)] / mean[(s, c, 0)] for s, c in states) / len(states) for k in ks]


def ranks(x):
    """Ranks with ties averaged (1-based)."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for m in range(i, j + 1):
            r[order[m]] = (i + j) / 2 + 1
        i = j + 1
    return r


def spearman(x, y):
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def u1_points():
    return list(csv.DictReader(open(U1)))


def main():
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})
    pts = u1_points()
    fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.25), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    for ax, (task, (short, g0)) in zip(axes, TASKS.items()):
        ak, o = authority(task)
        rows = sorted((int(r["k"]), float(r["gain_ratio"])) for r in pts
                      if r["benchmark"] == "robocasa" and r["task"] == short)
        ks, ratios = [0] + [k for k, _ in rows], [1.0] + [g for _, g in rows]
        ax.plot(ak, o, color=BLUE, lw=2, label="authority $O(k)$")
        ax.plot(ks, ratios, color=ORANGE, lw=2, marker="o", ms=5,
                markeredgecolor="white", markeredgewidth=1, label="DSRL gain / gain at $k=0$")
        ax.axhline(0, color=INK2, lw=0.5)
        ax.set_title(f"{task}\n(gain at $k=0$: +{g0:.2f})", fontsize=7, color=INK)
        ax.set_xlabel("flow step $k$ (0 = noise)")
        ax.set_xticks(range(0, 10, 3))
        ax.set_xlim(-0.3, 9.3)
        ax.set_ylim(-0.05, 1.3)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5)
        if ax is not axes[0]:
            ax.set_yticklabels([])
    axes[0].set_ylabel("fraction of $k=0$ value")
    ax = axes[3]
    for (key, label), marker in zip(SETTINGS, ("o", "s", "^")):  # shapes, not colours: blue / orange mean O / gain
        sel = [r for r in pts if (r["model"], r["benchmark"]) == key]
        ax.scatter([float(r["O_lowfreq_exec"]) for r in sel], [float(r["gain_ratio"]) for r in sel], s=20,
                   marker=marker, color=INK2, edgecolor="white", linewidth=0.8, label=label, zorder=3)
    ax.axhline(0, color=INK2, lw=0.5)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.15, 1.7)
    ax.set_xlabel("authority $O(k)$")
    ax.set_ylabel("gain / gain at $k=0$")
    rho = spearman([float(r["O_lowfreq_exec"]) for r in pts], [float(r["gain_ratio"]) for r in pts])
    print(f"pooled Spearman over {len(pts)} points: {rho:.3f}")
    ax.set_title(f"all settings, $k>0$\n(Spearman ${rho:.2f}$, $n={len(pts)}$)", fontsize=7, color=INK)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    handles, labels = axes[0].get_legend_handles_labels()  # the two curves of panels 1-3
    h4, l4 = axes[3].get_legend_handles_labels()  # the settings of panel 4
    fig.legend(handles + h4, labels + l4, frameon=False, fontsize=7, loc="lower center", ncol=5, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}.{ext}", dpi=200)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
