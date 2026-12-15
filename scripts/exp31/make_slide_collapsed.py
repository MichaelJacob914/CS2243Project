"""Clean, collapsed-Avoid slide figures with DPPO Diffusion Policies underline bracket:
1. slide_rob_guidance_all.png : All 5 robotics tasks (pi0.5 LIBERO + Avoid mean + Can + Transport + Square)
2. slide_rob_bon_regret.png   : All 4 robotics tasks (Avoid 6-cell mean + Square + Can + Transport)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/slides_clean"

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


def add_bracket(ax, x0, x1, y_frac, text):
    """Draw a clean horizontal underline bracket below the x-axis labels in axes x-data / y-axes coords."""
    trans = ax.get_xaxis_transform()
    ax.plot([x0, x0, x1, x1], [y_frac + 0.025, y_frac, y_frac, y_frac + 0.025],
            color="#555555", lw=1.2, transform=trans, clip_on=False)
    ax.text((x0 + x1) / 2, y_frac - 0.025, text, ha="center", va="top",
            fontsize=9.8, fontweight="medium", color="#444444", transform=trans, clip_on=False)


# 1. Aligned-Energy Gradient Guidance — pi0.5 LIBERO + Avoid (collapsed 4-cell mean)
def fig_guidance_all():
    tasks = ["π0.5 LIBERO", "Avoid (4 cells)"]
    avoid_one = np.array([83, 98, 65, 61], dtype=float)
    avoid_all = np.array([51, 59, 63, 61], dtype=float)

    one_late = [48.0, float(avoid_one.mean())]
    every = [38.0, float(avoid_all.mean())]
    err_one = [0.0, float(avoid_one.std(ddof=1) / np.sqrt(4))]
    err_all = [0.0, float(avoid_all.std(ddof=1) / np.sqrt(4))]

    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    x = np.array([0.0, 1.25])
    w = 0.34

    ax.bar(x - w / 2, one_late, width=w, yerr=err_one, capsize=4, color=C_ORANGE,
           error_kw=dict(ecolor="#333333", lw=1.3), label="One Late Step (t = T−1)", zorder=4)
    ax.bar(x + w / 2, every, width=w, yerr=err_all, capsize=4, color=C_STEEL,
           error_kw=dict(ecolor="#333333", lw=1.3), label="Every Step (all t)", zorder=3)

    ax.text(x[0] - w / 2, 50.5, "+48", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=C_ORANGE)
    ax.text(x[0] + w / 2, 40.5, "+38", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=C_NAVY)
    ax.text(x[1] - w / 2, one_late[1] + err_one[1] + 2.5, f"+{one_late[1]:.1f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=C_ORANGE)
    ax.text(x[1] + w / 2, every[1] + err_all[1] + 2.5, f"+{every[1]:.1f}", ha="center", va="bottom", fontsize=11.5, fontweight="bold", color=C_NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=11.5, fontweight="medium", color="#222222")
    ax.set_ylabel("Success / Redirect Gain over Base (pp)", fontsize=10.8, color="#333333", labelpad=8)
    ax.set_ylim(0, 106)
    ax.tick_params(axis="x", length=0, pad=8)
    style_ax(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="upper left")

    add_bracket(ax, x[0] - 0.36, x[0] + 0.36, -0.15, "VLA")
    add_bracket(ax, x[1] - 0.36, x[1] + 0.36, -0.15, "DPPO Diffusion Policy")

    plt.subplots_adjust(bottom=0.20)
    p = os.path.join(OUT, "slide_rob_guidance_late.png")
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", p)


# 2. Best-of-N Regret — Collapsed Avoid (6 cells mean) + Square + Can + Transport
def fig_bon_regret_collapsed():
    avoid_k0 = np.array([21.0, 23.7, 1.6, 15.7, 13.1, 48.4])
    avoid_mid = np.array([3.0, 2.1, 0.4, 1.7, 4.5, 9.1])
    avoid_last = np.array([56.4, 64.5, 64.0, 45.2, 33.8, 24.0])

    tasks = ["Avoid\n(6 cells)", "Square", "Can", "Transport"]
    r_k0 = [float(avoid_k0.mean()), 13.0, 10.8, 9.0]
    r_mid = [float(avoid_mid.mean()), 1.8, 2.3, 2.1]
    r_last = [float(avoid_last.mean()), 21.9, 29.1, 19.8]  # Transport k19 over N=2..16 = 19.8

    e_k0 = [float(avoid_k0.std(ddof=1) / np.sqrt(6)), 0, 0, 0]
    e_mid = [float(avoid_mid.std(ddof=1) / np.sqrt(6)), 0, 0, 0]
    e_last = [float(avoid_last.std(ddof=1) / np.sqrt(6)), 0, 0, 0]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = np.arange(len(tasks))
    w = 0.25
    ax.bar(x - w, r_k0, width=w, yerr=e_k0, capsize=3, color=C_NAVY, error_kw=dict(ecolor="#333333", lw=1.2), label="Always t = 0", zorder=3)
    ax.bar(x, r_mid, width=w, yerr=e_mid, capsize=3, color=C_ORANGE, error_kw=dict(ecolor="#333333", lw=1.2), label="Fixed Intermediate t", zorder=4)
    ax.bar(x + w, r_last, width=w, yerr=e_last, capsize=3, color=C_GRAY, error_kw=dict(ecolor="#333333", lw=1.2), label="Always Last Step", zorder=3)

    for xi, v0, vm, vl, s0, sm, sl in zip(x, r_k0, r_mid, r_last, e_k0, e_mid, e_last):
        ax.text(xi - w, v0 + s0 + 1.2, f"{v0:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_NAVY)
        ax.text(xi, vm + sm + 1.2, f"{vm:.1f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_ORANGE)
        ax.text(xi + w, vl + sl + 1.2, f"{vl:.1f}", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#666666")

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=10.8, color="#222222")
    ax.set_ylabel("Mean Regret vs. Best t (pp, lower is better)", fontsize=10.5, color="#333333", labelpad=8)
    ax.set_ylim(0, 64)
    ax.tick_params(axis="x", length=0, pad=7)
    style_ax(ax)
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="upper right")

    add_bracket(ax, x[0] - 0.38, x[3] + 0.38, -0.17, "DPPO Diffusion Policies")

    plt.subplots_adjust(bottom=0.22)
    p = os.path.join(OUT, "slide_rob_bon_regret.png")
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", p)


if __name__ == "__main__":
    fig_guidance_all()
    fig_bon_regret_collapsed()
