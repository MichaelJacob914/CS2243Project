"""Redesigned, publication-ready Section 3 (Guidance) figures.

Replaces the cluttered michael_gradient_cost_gain.png (cryptic internal IDs) and
michael_pi05_libero_tradeoff.png (unconnected 25-dot scatter) with three clean,
self-explanatory figures built strictly from verified original CSVs and notes:

  1. guidance_one_step_vs_all_steps.png
     All tasks side-by-side (aligned, weakly aligned, null, and misaligned energies):
     one late gradient step vs. guiding every step.
  2. guidance_avoid_cost_vs_gain.png
     Clean Pareto curves (gain vs. network evaluations per chunk) on D3IL Avoid
     (DPPO MLP m1/m2/m3) from figures/exp24/cost_gain.csv, with plain-English labels.
  3. guidance_pi05_by_step.png
     pi0.5 LIBERO-10 redirect gain & instructed-object retention vs. flow step k
     (mean +/- min-max across 3 init sets) from figures/exp24/libero_tradeoff.csv.

Usage:
    python3 scripts/exp28/redesign_rl_guidance_figs.py \
        report/presentation-assets-2026-12-09/3_guidance
"""

import collections
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK = "#1f2937"
MUTED = "#6b7280"
GRID = "#e5e7eb"
C_ONE = "#0072B2"    # Okabe-Ito blue (one late gradient step)
C_ALL = "#E69F00"    # Okabe-Ito orange (every step)
C_SEL = "#009E73"    # Okabe-Ito bluish green (best-of-N select)
C_HYB = "#CC79A7"    # Okabe-Ito reddish purple (select + k7 grad)
C_NEG = "#D55E00"    # Okabe-Ito vermillion (negative / hurts)


def style_ax(ax, grid_axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9ca3af")
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def make_one_step_vs_all(out_dir):
    """Headline Section 3 figure: one late step vs every step across ALL tasks,
    explicitly including null (transport) and negative (square) results."""
    # Verified values from tab_overview.md Section 3 / STEERING-RESULTS-2026-12-06.md / exp_23 / exp_24
    rows = [
        # (label, one_step_pp, all_steps_pp, group, note)
        ("Avoid m2 gap 8\n(DPPO MLP, OmniGuide attraction)", 98.0, 59.0, "aligned", "k7 vs all"),
        ("Avoid m1 gap 7\n(DPPO MLP, OmniGuide attraction)", 83.0, 51.0, "aligned", "k7 vs all"),
        ("Avoid m3 gap 8\n(DPPO MLP, OmniGuide attraction)", 65.0, 63.0, "aligned", "k7 vs all"),
        ("Avoid m3 gap 5\n(DPPO MLP, OmniGuide attraction)", 61.0, 61.0, "aligned", "k7 vs all"),
        ("π0.5 LIBERO redirect\n(VLA, target distance)", 48.0, 38.0, "aligned", "k9 (+3% time) vs all (+26%)"),
        ("π0.5 LIBERO-10 (3 init sets)\n(VLA, target distance)", 33.7, 25.0, "aligned", "k9 mean vs all mean"),
        ("robomimic can\n(DPPO MLP, OmniGuide attraction)", 14.0, 16.0, "other", "weakly aligned"),
        ("robomimic transport\n(DPPO MLP, OmniGuide attraction)", 0.0, 0.0, "null", "null (within ±10 pp)"),
        ("robomimic square\n(DPPO MLP, OmniGuide attraction)", 0.0, -21.5, "neg", "misaligned (all: −12 to −31 pp)"),
    ]

    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    style_ax(ax, grid_axis="x")
    y = np.arange(len(rows))[::-1]
    h = 0.36

    for yi, (lbl, v_one, v_all, grp, note) in zip(y, rows):
        if grp == "null":
            ax.barh(yi, 0.4, height=h * 1.6, color="#d1d5db", edgecolor="none")
            ax.text(2.5, yi, "Null result (both within ±10 pp)", va="center", ha="left",
                    fontsize=8, color=MUTED, style="italic")
            continue

        c_one = C_ONE if grp != "neg" else "#9ca3af"
        c_all = C_ALL if grp != "neg" else C_NEG

        if grp != "neg":
            ax.barh(yi + h / 2, v_one, height=h, color=c_one, label="One late gradient step" if yi == y[0] else None)
            ax.barh(yi - h / 2, v_all, height=h, color=c_all, label="Guide every step" if yi == y[0] else None)
            ax.text(v_one + 1.5, yi + h / 2, f"+{v_one:.1f}" if v_one % 1 else f"+{int(v_one)}",
                    va="center", ha="left", fontsize=8, fontweight="bold", color=C_ONE)
            ax.text(v_all + 1.5, yi - h / 2, f"+{v_all:.1f}" if v_all % 1 else f"+{int(v_all)}",
                    va="center", ha="left", fontsize=8, color="#92400e")
        else:
            # Square: one step = no gain / hurts; every step = -12 / -31 pp at two strengths (exp_23 §Results)
            ax.barh(yi - h / 2, -12.0, height=h, color=C_NEG, alpha=0.85)
            ax.barh(yi - h / 2, -31.0, height=h, color=C_NEG, alpha=0.4)
            ax.text(2.5, yi - h / 2, "Every step: −12 / −31 pp", va="center", ha="left",
                    fontsize=8, fontweight="bold", color=C_NEG)
            ax.text(2.5, yi + h / 2, "One step: no gain / hurts", va="center", ha="left",
                    fontsize=8, color=MUTED, style="italic")

    # Divider between aligned energies and OmniGuide attraction energies on robomimic
    div_y = y[5] - 0.5
    ax.axhline(div_y, color="#9ca3af", linestyle="--", linewidth=0.9)
    # Labels sit left of zero, where no bars are drawn, so they never collide with value labels
    ax.text(-60, div_y + 0.12, "\u2191 Energy aligned with the task", ha="left", va="bottom",
            fontsize=7.5, color=MUTED, fontweight="bold")
    ax.text(-60, div_y - 0.14, "\u2193 robomimic: energy not aligned", ha="left", va="top",
            fontsize=7.5, color=MUTED, fontweight="bold")

    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.3)
    ax.set_xlim(-62, 112)
    ax.set_xlabel("Gain over base policy (percentage points, strength matched)", fontsize=9, color=INK)
    ax.set_title("Gradient guidance: one late step matches or beats every step when energy aligns\n"
                 "(null or negative on robomimic, where the OmniGuide attraction energy is not aligned with the task)",
                 fontsize=10, fontweight="bold", color=INK, loc="left", pad=10)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guidance_one_step_vs_all_steps.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _pareto(pts):
    out, best = [], -np.inf
    for p in sorted(pts, key=lambda d: (d["nfe"], -d["gain"])):
        if p["gain"] > best:
            out.append(p)
            best = p["gain"]
    return out


def make_avoid_cost_vs_gain(csv_path, out_dir):
    """Clean Pareto-only replacement for michael_gradient_cost_gain.png."""
    by_panel = collections.defaultdict(list)
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            by_panel[r["panel"]].append(
                dict(
                    condition=r["condition"],
                    family=r["family"],
                    nfe=int(r["nfe"]),
                    gain=float(r["gain"]) * 100.0,  # percentage points
                )
            )

    panels = [
        ("m1 gap 6, attractor energy", "m1 gap 6\n(attractor energy)"),
        ("m2 gap 8, attractor energy", "m2 gap 8\n(attractor energy)"),
        ("m3 gap 5, attractor energy", "m3 gap 5\n(attractor energy)"),
        ("m3 gap 5, collision-aware energy", "m3 gap 5\n(collision-aware energy)"),
    ]
    fam_cfg = [
        ("gradient", "Gradient guidance", C_ONE, "o", "-"),
        ("select", "Best-of-N (select)", C_SEL, "s", "-"),
        ("select + k7 gradient", "Select + k7 gradient", C_HYB, "^", "--"),
    ]

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.6), sharey=True)
    for ax, (key, title) in zip(axes, panels):
        style_ax(ax, grid_axis="y")
        pts = by_panel[key]
        for fam, label, color, marker, ls in fam_cfg:
            fpts = _pareto([p for p in pts if p["family"] == fam])
            if not fpts:
                continue
            xs = [p["nfe"] for p in fpts]
            ys = [p["gain"] for p in fpts]
            ax.plot(xs, ys, color=color, linestyle=ls, linewidth=2.0, marker=marker,
                    markersize=5.5, markeredgecolor="white", markeredgewidth=0.8, label=label)

            # Plain-English callout on the cheapest gradient point and the peak select point
            if fam == "gradient":
                p0 = fpts[0]
                ax.annotate(f"1 step (k7)\n{p0['gain']:+.0f} pp",
                            (p0["nfe"], p0["gain"]),
                            xytext=(6, -16 if p0["gain"] > 80 else 6),
                            textcoords="offset points", fontsize=7.5, color=color, fontweight="bold")
            elif fam == "select":
                p_end = fpts[-1]
                ax.annotate(f"peak select\n{p_end['gain']:+.0f} pp",
                            (p_end["nfe"], p_end["gain"]),
                            xytext=(4, -26 if p_end["gain"] > 20 else 8),
                            textcoords="offset points", fontsize=7.3, color=color, ha="center")

        ax.set_xscale("log", base=2)
        ax.set_xticks([8, 16, 32, 64, 128, 256])
        ax.set_xticklabels(["8", "16", "32", "64", "128", "256"])
        ax.minorticks_off()
        ax.axhline(0, color="#9ca3af", linewidth=0.9)
        ax.set_title(title, fontsize=9, fontweight="bold", color=INK, loc="left")
        ax.set_xlabel("Network evals / chunk (base = 8)", fontsize=8.2, color=INK)

    axes[0].set_ylabel("Target-gap gain vs. base (pp)", fontsize=9, color=INK)
    axes[0].set_ylim(-15, 110)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=3, loc="lower center",
               bbox_to_anchor=(0.5, -0.08), fontsize=8.8)
    fig.suptitle("D3IL Avoid (DPPO MLP m1/m2/m3, K = 8): Best gain vs. compute (Pareto frontiers only)\n"
                 "One k7 gradient step (+2 evals) is the cheapest gain; Best-of-N beats it only with collision-aware energy at ≥64 evals",
                 fontsize=9.8, fontweight="bold", color=INK, x=0.01, ha="left", y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guidance_avoid_cost_vs_gain.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_pi05_by_step(csv_path, out_dir):
    """Clean 2-panel replacement for michael_pi05_libero_tradeoff.png."""
    data = collections.defaultdict(lambda: {"gain": [], "instr": []})
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            data[(r["step"], r["lam_rank"])]["gain"].append(float(r["lift_gain"]) * 100.0)
            data[(r["step"], r["lam_rank"])]["instr"].append(float(r["instr_lift"]) * 100.0)

    steps = ["k2", "k5", "k7", "k8", "k9", "all"]
    x = np.arange(len(steps))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8), sharex=True)

    for rank, label, color, marker, ls in [
        ("large", "Strong guidance (large λ)", C_ONE, "o", "-"),
        ("small", "Weak guidance (small λ)", C_ALL, "s", "--"),
    ]:
        g_mean = [np.mean(data[(s, rank)]["gain"]) for s in steps]
        g_lo = [np.min(data[(s, rank)]["gain"]) for s in steps]
        g_hi = [np.max(data[(s, rank)]["gain"]) for s in steps]

        i_mean = [np.mean(data[(s, rank)]["instr"]) for s in steps]
        i_lo = [np.min(data[(s, rank)]["instr"]) for s in steps]
        i_hi = [np.max(data[(s, rank)]["instr"]) for s in steps]

        # Plot single-step curve (k2..k9) and separate marker for "all"
        ax1.plot(x[:-1], g_mean[:-1], color=color, linestyle=ls, marker=marker, linewidth=2.0,
                 markersize=6, label=label)
        ax1.fill_between(x[:-1], g_lo[:-1], g_hi[:-1], color=color, alpha=0.14)
        ax1.errorbar([x[-1]], [g_mean[-1]], yerr=[[g_mean[-1] - g_lo[-1]], [g_hi[-1] - g_mean[-1]]],
                     color=color, marker=marker, markersize=6.5, capsize=3, linestyle="none")

        ax2.plot(x[:-1], i_mean[:-1], color=color, linestyle=ls, marker=marker, linewidth=2.0,
                 markersize=6, label=label)
        ax2.fill_between(x[:-1], i_lo[:-1], i_hi[:-1], color=color, alpha=0.14)
        ax2.errorbar([x[-1]], [i_mean[-1]], yerr=[[i_mean[-1] - i_lo[-1]], [i_hi[-1] - i_mean[-1]]],
                     color=color, marker=marker, markersize=6.5, capsize=3, linestyle="none")

    style_ax(ax1, grid_axis="y")
    ax1.axhline(0, color=C_NEG, linestyle=":", linewidth=1.2)
    ax1.text(0.05, 1.5, "Best-of-N select: 0 / 1,200 redirects (0 pp)", fontsize=7.5, color=C_NEG)
    ax1.axvline(4.5, color="#d1d5db", linestyle="--", linewidth=0.9)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["k2", "k5", "k7", "k8", "k9\n(last)", "All\nsteps"])
    ax1.set_ylabel("Redirect gain to target object (pp)", fontsize=9, color=INK)
    ax1.set_title("a. Redirecting π0.5 to a non-instructed object", fontsize=9.2, fontweight="bold", color=INK, loc="left")
    ax1.set_ylim(-3, 44)

    style_ax(ax2, grid_axis="y")
    ax2.axhline(70.0, color=MUTED, linestyle="--", linewidth=1.1)
    ax2.text(0.05, 71.5, "Base π0.5 instructed-object lift (70%)", fontsize=7.5, color=MUTED)
    ax2.axvline(4.5, color="#d1d5db", linestyle="--", linewidth=0.9)
    ax2.set_ylabel("Instructed-object lift rate (%)", fontsize=9, color=INK)
    ax2.set_title("b. Original language instruction retention", fontsize=9.2, fontweight="bold", color=INK, loc="left")
    ax2.set_ylim(-3, 80)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=2, loc="lower center",
               bbox_to_anchor=(0.5, -0.06), fontsize=8.8)
    fig.suptitle("π0.5 on LIBERO-10 (K = 10 flow steps, 3 init sets × 100 eps; shaded = min–max range)\n"
                 "One last-step push (k9) redirects more than guiding every step (+33.7 vs +25.0 pp) while overriding the prompt",
                 fontsize=9.6, fontweight="bold", color=INK, x=0.01, ha="left", y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "guidance_pi05_by_step.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "report/presentation-assets-2026-12-09/3_guidance"
    os.makedirs(out_dir, exist_ok=True)
    make_one_step_vs_all(out_dir)
    make_avoid_cost_vs_gain("figures/exp24/cost_gain.csv", out_dir)
    make_pi05_by_step("figures/exp24/libero_tradeoff.csv", out_dir)
    print("Wrote 3 redesigned guidance figures to", out_dir)


if __name__ == "__main__":
    main()
