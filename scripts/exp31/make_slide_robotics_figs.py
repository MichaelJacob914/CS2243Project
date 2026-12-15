"""Generate 7 clean, minimal, title-free robotics slide figures in a single consistent palette
matching noise_invariance_spectrum.png and slide_image_pareto.png.

Output folder: report/presentation-assets-2026-12-09/slides_clean/
(Also copies the 3 already-approved slide figures there so every final slide PNG is in one place.)
"""
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09"
OUT = os.path.join(ROOT, "slides_clean")
os.makedirs(OUT, exist_ok=True)

# Consistent minimalist palette
C_NAVY = "#2E4C7D"     # k=0 / baseline / standard
C_STEEL = "#6C92C4"    # secondary / every-step / alternative
C_ORANGE = "#E05A2B"   # highlighted / intermediate / winner
C_GRAY = "#9AA4B2"     # base / last-step / control
C_TRACK = "#F0F2F5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})


def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.tick_params(colors="#333333", labelsize=10)
    if grid_axis:
        ax.grid(axis=grid_axis, linestyle="--", alpha=0.35, color="#AAAAAA", zorder=0)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved:", p)


# R1: Transport DSRL 3-seed comparison (Charles, 9M env steps, L3 mean)
def fig_r1_transport_dsrl():
    labels = ["Base", "t = 0\n(DSRL)", "t = 3", "t = 5", "Adaptive\nt", "Random\nt"]
    means = [19.5, 83.2, 89.6, 91.0, 90.8, 84.4]
    seeds = [
        [],
        [83.2, 84.2, 82.2],
        [90.8, 89.7, 88.3],
        [90.3, 92.0, 90.8],
        [91.0, 90.8, 90.7],
        [80.5, 90.0, 82.8],
    ]
    colors = [C_GRAY, C_NAVY, C_STEEL, C_ORANGE, C_STEEL, C_GRAY]

    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    x = np.arange(len(labels))
    ax.bar(x, means, width=0.56, color=colors, zorder=3)
    for xi, m, ss in zip(x, means, seeds):
        top = m
        if ss:
            jitter = np.linspace(-0.10, 0.10, len(ss))
            ax.scatter(xi + jitter, ss, color="#111111", s=26, zorder=5, alpha=0.85)
            top = max(m, max(ss))
        ax.text(xi, top + 2.6, f"{m:.1f}%", ha="center", va="bottom",
                fontsize=11, fontweight="bold", color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.5, color="#222222")
    ax.set_ylabel("Deterministic Success (%)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="x", length=0, pad=7)
    style_ax(ax, "y")
    plt.tight_layout()
    save(fig, "slide_rob_rl_transport.png")


# R2: Confound-free Can tight bounded control (param=kick, x_T matched, 1M steps)
def fig_r2_can_tight_bounds():
    ks = [0, 2, 4, 6]
    c050 = [95.0, 87.0, 78.0, 65.7]
    c025 = [69.3, 55.0, 43.3, 42.3]

    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    ax.axhline(42.1, color=C_GRAY, ls=":", lw=1.6, label="Base policy (42.1%)", zorder=2)
    ax.plot(ks, c050, color=C_NAVY, marker="o", markersize=8, lw=2.5, label="Bound c = 0.50", zorder=4)
    ax.plot(ks, c025, color=C_ORANGE, marker="s", markersize=8, lw=2.5, ls="--", label="Bound c = 0.25", zorder=4)

    for k, y in zip(ks, c050):
        ax.annotate(f"{y:.1f}%", (k, y), textcoords="offset points", xytext=(0, 9),
                    ha="center", fontsize=10, fontweight="bold", color=C_NAVY)
    for k, y in zip(ks, c025):
        dy = -17 if k == 6 else 9
        ax.annotate(f"{y:.1f}%", (k, y), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=10, fontweight="bold", color=C_ORANGE)

    ax.set_xticks(ks)
    ax.set_xticklabels([f"t = {k}" for k in ks], fontsize=11)
    ax.set_xlabel("Steering Step t (T = 8)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylabel("Deterministic Success (%, L3)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylim(30, 108)
    ax.set_yticks([40, 60, 80, 100])
    ax.set_yticklabels(["40%", "60%", "80%", "100%"])
    style_ax(ax, "y")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="lower left")
    plt.tight_layout()
    save(fig, "slide_rob_rl_can_bounds.png")


# R3: Avoid DSRL Collapse Rate at 12k vs 8k Peak Success
def fig_r3_avoid_collapse():
    labels = ["t = 0", "t = 2", "t = 4", "t = 6"]
    collapse = [10 / 12 * 100, 5 / 12 * 100, 0.0, 0.0]
    counts = ["10 / 12", "5 / 12", "0 / 12", "0 / 12"]
    colors = [C_ORANGE, C_STEEL, C_NAVY, C_GRAY]

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    x = np.arange(len(labels))
    ax.bar(x, collapse, width=0.52, color=colors, zorder=3)
    ax.bar(x, [100 - v for v in collapse], bottom=collapse, width=0.52, color=C_TRACK, zorder=2)
    for xi, v, cnt in zip(x, collapse, counts):
        ax.text(xi, v + 3.0, cnt, ha="center", va="bottom",
                fontsize=12.5, fontweight="bold", color="#222222")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11.5, color="#222222")
    ax.set_ylabel("Runs Collapsed (<20% at 12k steps)", fontsize=10.5, color="#333333", labelpad=8)
    ax.set_ylim(0, 102)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.tick_params(axis="x", length=0, pad=8)
    style_ax(ax, "y")
    plt.tight_layout()
    save(fig, "slide_rob_rl_avoid_collapse.png")


# R4: Best-of-N Critic Hacking as N grows (Avoid m1 gap 5)
def fig_r4_bon_hacking():
    ns = [2, 4, 8, 16, 32, 64]
    x = np.arange(len(ns))
    k0 = [58, 74, 70, 60, 34, 3]
    k3 = [41, 71, 74, 74, 72, 68]

    fig, ax = plt.subplots(figsize=(6.6, 4.3))
    ax.plot(x, k0, color=C_NAVY, marker="s", markersize=8, lw=2.5, ls="--", label="t = 0 (standard Best-of-N)", zorder=3)
    ax.plot(x, k3, color=C_ORANGE, marker="o", markersize=8, lw=2.7, label="t = 3 (intermediate)", zorder=4)

    for xi, y0, y3 in zip(x, k0, k3):
        if xi in (0, 1, 4, 5):
            dy0 = 9 if xi in (0, 1) else -16
            ax.annotate(f"+{y0}", (xi, y0), textcoords="offset points", xytext=(0, dy0),
                        ha="center", fontsize=9.8, fontweight="bold", color=C_NAVY)
        if xi in (0, 2, 5):
            ax.annotate(f"+{y3}", (xi, y3), textcoords="offset points", xytext=(0, 9 if xi != 0 else -16),
                        ha="center", fontsize=9.8, fontweight="bold", color=C_ORANGE)

    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {n}" for n in ns], fontsize=10.5)
    ax.set_xlabel("Number of Candidates N", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylabel("Success Gain over Base (pp)", fontsize=11, color="#333333", labelpad=8)
    ax.set_ylim(-5, 88)
    style_ax(ax, "y")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="lower left")
    plt.tight_layout()
    save(fig, "slide_rob_bon_hacking.png")


# R5: Best-of-N Regret Across All 9 Settings (Avoid + Robomimic)
def fig_r5_bon_regret():
    settings = [
        "Avoid m1 g5", "Avoid m2 g5", "Avoid m3 g5",
        "Avoid m1 g6", "Avoid m2 g7", "Avoid m3 g8",
        "Square", "Can", "Transport",
    ]
    r_k0 = [21.0, 23.7, 1.6, 15.7, 13.1, 48.4, 13.0, 10.8, 9.0]
    r_mid = [3.0, 2.1, 0.4, 1.7, 4.5, 9.1, 1.8, 2.3, 2.1]
    r_last = [56.4, 64.5, 64.0, 45.2, 33.8, 24.0, 21.9, 29.1, 6.8]

    fig, ax = plt.subplots(figsize=(8.6, 4.5))
    x = np.arange(len(settings))
    w = 0.26
    ax.bar(x - w, r_k0, width=w, color=C_NAVY, label="Always t = 0", zorder=3)
    ax.bar(x, r_mid, width=w, color=C_ORANGE, label="Fixed Intermediate t", zorder=4)
    ax.bar(x + w, r_last, width=w, color=C_GRAY, label="Always Last Step", zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(settings, fontsize=9.8, rotation=22, ha="right", color="#222222")
    ax.set_ylabel("Mean Regret vs. Best t (pp, lower is better)", fontsize=10.5, color="#333333", labelpad=8)
    ax.set_ylim(0, 72)
    style_ax(ax, "y")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="upper right")
    plt.tight_layout()
    save(fig, "slide_rob_bon_regret.png")


# R6: Gradient Guidance — One Late Step vs. Every Step (Aligned Energies)
def fig_r6_guidance_late():
    tasks = ["π0.5\nLIBERO", "Avoid\nm1 g7", "Avoid\nm2 g8", "Avoid\nm3 g8", "Avoid\nm3 g5"]
    one_late = [48, 83, 98, 65, 61]
    every = [38, 51, 59, 63, 61]

    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    x = np.arange(len(tasks))
    w = 0.34
    ax.bar(x - w / 2, one_late, width=w, color=C_ORANGE, label="One Late Step (t = T−1)", zorder=4)
    ax.bar(x + w / 2, every, width=w, color=C_STEEL, label="Every Step (all t)", zorder=3)

    for xi, v1, v2 in zip(x, one_late, every):
        ax.text(xi - w / 2, v1 + 2.0, f"+{v1}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_ORANGE)
        ax.text(xi + w / 2, v2 + 2.0, f"+{v2}", ha="center", va="bottom", fontsize=10, fontweight="bold", color=C_NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize=10.5, color="#222222")
    ax.set_ylabel("Success / Redirect Gain over Base (pp)", fontsize=10.5, color="#333333", labelpad=8)
    ax.set_ylim(0, 112)
    ax.tick_params(axis="x", length=0, pad=7)
    style_ax(ax, "y")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="upper right")
    plt.tight_layout()
    save(fig, "slide_rob_guidance_late.png")


# R7: Two-Probe Step Selection Rule (Regret across 6 Avoid regimes)
def fig_r7_probe_rule():
    regimes = [
        "Attractor\n(seed 0)", "Attractor\n(seed 1)",
        "Collision\n(seed 0)", "Collision\n(seed 1)",
        "Collision\n(prosp.)", "Learned Critic\n(prosp.)",
    ]
    always_k0 = [28.1, 21.8, 7.7, 8.0, 13.0, 9.7]
    always_cal = [4.4, 5.4, 14.9, 14.1, 7.7, 5.1]
    two_probe = [2.7, 3.0, 3.6, 3.3, 2.0, 1.0]

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    x = np.arange(len(regimes))
    w = 0.25
    ax.bar(x - w, always_k0, width=w, color=C_NAVY, label="Always t = 0", zorder=3)
    ax.bar(x, always_cal, width=w, color=C_STEEL, label="Always Fixed Late t", zorder=3)
    ax.bar(x + w, two_probe, width=w, color=C_ORANGE, label="Two-Probe Rule", zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels(regimes, fontsize=9.8, color="#222222")
    ax.set_ylabel("Held-Out Regret (pp, lower is better)", fontsize=10.5, color="#333333", labelpad=8)
    ax.set_ylim(0, 33)
    ax.tick_params(axis="x", length=0, pad=7)
    style_ax(ax, "y")
    ax.legend(frameon=True, facecolor="white", edgecolor="#E0E0E0", fontsize=10, loc="upper right")
    plt.tight_layout()
    save(fig, "slide_rob_probe_rule.png")


if __name__ == "__main__":
    fig_r1_transport_dsrl()
    fig_r2_can_tight_bounds()
    fig_r3_avoid_collapse()
    fig_r4_bon_hacking()
    fig_r5_bon_regret()
    fig_r6_guidance_late()
    fig_r7_probe_rule()

    # Copy the 3 already-approved slide figures into slides_clean/ so everything is in one folder
    for src, dst_name in [
        (os.path.join(ROOT, "8_images/noise_invariance_spectrum.png"), "slide_noise_invariance.png"),
        (os.path.join(ROOT, "9_sd35/slide_image_strip.png"), "slide_image_strip.png"),
        (os.path.join(ROOT, "9_sd35/slide_image_pareto.png"), "slide_image_pareto.png"),
    ]:
        shutil.copy2(src, os.path.join(OUT, dst_name))
        print("Copied:", os.path.join(OUT, dst_name))
