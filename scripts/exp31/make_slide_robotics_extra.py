"""Generate 4 additional clean, title-free robotics slide figures (null results + pi0.5 + robomimic guidance)
in the exact same palette as slides_clean/.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/slides_clean"
SWEEP_JSON = "/n/home12/mgjacob/CS2243Project-charles/report/assets/data/fig2_sweep.json"

C_NAVY = "#2E4C7D"
C_STEEL = "#6C92C4"
C_ORANGE = "#E05A2B"
C_GRAY = "#9AA4B2"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(colors="#333333", labelsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#AAAAAA", zorder=0)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", p)


rows = json.load(open(SWEEP_JSON))["rows"]


# 1. Can DSRL k-sweep (null result: flat k0..k3, drops k4..k7)
def fig_can_sweep():
    pts = sorted([(r["k"], r["final_success"] * 100.0) for r in rows if r["task"] == "can"])
    ks, ys = zip(*pts)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(42.1, color=C_GRAY, ls=":", lw=1.6, label="Base policy (42.1%)", zorder=2)
    ax.plot(ks, ys, color=C_NAVY, marker="o", markersize=8, lw=2.5, zorder=4)
    for k, y in zip(ks, ys):
        ax.annotate(f"{y:.0f}%", (k, y), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=9.5, fontweight="bold", color=C_NAVY)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"t={k}" for k in ks], fontsize=10)
    ax.set_xlabel("Steering Step t (T = 8)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylabel("Deterministic Success (%)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylim(30, 108)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_yticklabels(["40%", "60%", "80%", "100%"])
    style_ax(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="lower left")
    plt.tight_layout()
    save(fig, "slide_rob_rl_can_sweep.png")


# 2. Square DSRL k-sweep (null result: flat k0..k6, drops at k7)
def fig_square_sweep():
    pts = sorted([(r["k"], r["final_success"] * 100.0) for r in rows if r["task"] == "square"])
    ks, ys = zip(*pts)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.axhline(50.5, color=C_GRAY, ls=":", lw=1.6, label="Base policy (50.5%)", zorder=2)
    ax.plot(ks, ys, color=C_NAVY, marker="o", markersize=8, lw=2.5, zorder=4)
    for k, y in zip(ks, ys):
        dy = -16 if k == 7 else 9
        ax.annotate(f"{y:.0f}%", (k, y), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=9.5, fontweight="bold", color=C_NAVY)
    ax.set_xticks(ks)
    ax.set_xticklabels([f"t={k}" for k in ks], fontsize=10)
    ax.set_xlabel("Steering Step t (T = 8)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylabel("Deterministic Success (%)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylim(35, 108)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_yticklabels(["40%", "60%", "80%", "100%"])
    style_ax(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="lower left")
    plt.tight_layout()
    save(fig, "slide_rob_rl_square_sweep.png")


# 3. pi0.5 LIBERO DSRL (4 tasks, 3 seeds, 1M steps: all k tie at 92-99%)
def fig_pi05_libero():
    tasks = ["LIBERO-10\n#8", "LIBERO-90\n#14", "LIBERO-90\n#28", "LIBERO-90\n#77"]
    base = [74.0, 26.0, 50.0, 20.0]
    k0 = [93.6, 95.1, 98.4, 99.1]
    k3 = [93.1, 94.9, 99.1, 98.7]
    adap = [91.8, 94.2, 99.3, 97.1]

    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    x = np.arange(len(tasks))
    w = 0.19
    ax.bar(x - 1.5 * w, base, width=w, color=C_GRAY, label="π0.5", zorder=3)
    ax.bar(x - 0.5 * w, k0, width=w, color=C_NAVY, label="t = 0 (DSRL)", zorder=3)
    ax.bar(x + 0.5 * w, k3, width=w, color=C_ORANGE, label="Intermediate (t = 3)", zorder=4)
    ax.bar(x + 1.5 * w, adap, width=w, color=C_STEEL, label="Adaptive t", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=10.5, color="#222222")
    ax.set_ylabel("Success Rate (%, 3 seeds)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="x", length=0, pad=7)
    style_ax(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=9.5, ncol=2, loc="upper left")
    plt.tight_layout()
    save(fig, "slide_rob_rl_pi05_libero.png")


# 4. Robomimic Gradient Guidance (hand-written energies: modest / null / negative)
def fig_guidance_robomimic():
    tasks = ["Can", "Transport", "Square"]
    one_step = [14.0, 0.0, -6.0]      # Can +14, Transport null (~0, within ±10), Square hurts
    every_step = [16.0, 0.0, -21.5]   # Can +16, Transport null, Square -12 / -31 (midpoint -21.5)

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    x = np.arange(len(tasks))
    w = 0.34
    ax.axhline(0, color="#555555", lw=1.0, zorder=2)
    ax.bar(x - w / 2, one_step, width=w, color=C_ORANGE, label="One Step", zorder=4)
    ax.bar(x + w / 2, every_step, width=w, color=C_STEEL, label="Every Step", zorder=3)

    ax.text(0 - w / 2, 16, "+14", ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_ORANGE)
    ax.text(0 + w / 2, 18, "+16", ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_NAVY)
    ax.text(1, 3, "Null (±10)", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color="#555555")
    ax.text(2 - w / 2, -8, "No gain", ha="center", va="top", fontsize=9.2, fontweight="bold", color=C_ORANGE)
    ax.text(2 + w / 2, -23.5, "−12 to −31", ha="center", va="top", fontsize=9.5, fontweight="bold", color=C_NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=11, color="#222222")
    ax.set_ylabel("Success Gain over Base (pp)", fontsize=10.8, color="#333333", labelpad=8)
    ax.set_ylim(-36, 28)
    ax.tick_params(axis="x", length=0, pad=7)
    style_ax(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="upper right")
    plt.tight_layout()
    save(fig, "slide_rob_guidance_robomimic.png")


if __name__ == "__main__":
    fig_can_sweep()
    fig_square_sweep()
    fig_pi05_libero()
    fig_guidance_robomimic()
