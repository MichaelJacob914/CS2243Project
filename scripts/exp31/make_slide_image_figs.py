"""Generate two minimalist, title-free slide figures matching noise_invariance_spectrum.png:
1. slide_image_strip.png  : 5-panel SD3.5-Medium dual_warm strip (Base | k=0 | k=8 | k=12 | k=19)
2. slide_image_pareto.png : DiT-XL-2-256 (n=64) Dual-Objective Pareto (Guidance + Fair Image DSRL)
"""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT_DIR = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/9_sd35"
SLIDES_DIR = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/slides_clean"
ART_DIR = "/n/home12/mgjacob/.gemini/antigravity/brain/52b0c2b0-7dc8-46cc-8ec7-3c149f4d703f"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})


def _extract_tiles(src_path, ref_box=None):
    im = np.array(Image.open(src_path).convert("RGB"))
    if ref_box is not None:
        y0_in, y1_in, segs = ref_box
        return [im[y0_in:y1_in, x0:x1] for x0, x1 in segs], ref_box
    is_nonwhite = (im < 248).any(axis=2)
    row_frac = is_nonwhite.mean(axis=1)
    rs = np.where(row_frac > 0.45)[0]
    y0_in, y1_in = int(rs[0]) + 5, int(rs[-1]) - 5
    col_frac = is_nonwhite[y0_in:y1_in, :].mean(axis=0)
    mask_c = col_frac > 0.5
    segs, in_seg = [], False
    for x, m in enumerate(mask_c):
        if m and not in_seg:
            s, in_seg = x, True
        elif not m and in_seg:
            if x - s > 100:
                segs.append((s + 4, x - 4))
            in_seg = False
    if in_seg and len(mask_c) - s > 100:
        segs.append((s + 4, len(mask_c) - 4))
    assert len(segs) == 7, f"Expected 7 tiles in {src_path}, found {len(segs)}"
    return [im[y0_in:y1_in, x0:x1] for x0, x1 in segs], (y0_in, y1_in, segs)


def make_clean_strip():
    """Matched 2-row x 5-col SD3.5-Medium dual_warm dog strip: Gradient Guidance vs Noise Opt (DSRL)."""
    base_dir = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp31_sd35_steering/runs/prod_dual/strips"
    tiles_g, ref_box = _extract_tiles(f"{base_dir}/dual_warm_guidance_s0.png")
    tiles_n, _ = _extract_tiles(f"{base_dir}/dual_warm_noiseopt_s0.png", ref_box=ref_box)

    # Indices [0 (Base), 1 (t=0), 3 (t=8), 4 (t=12), 6 (t=19)]
    pick = [0, 1, 3, 4, 6]
    col_labels = ["Base", "t = 0", "t = 8", "t = 12", "t = 19"]
    sub_g = ["+0.27  |  73%", "−1.00  |   0%", "+0.63  |  71%", "+0.48  |  68%", "+0.37  |  74%"]
    sub_n = ["+0.27  |  73%", "+0.65  |  54%", "+0.95  |  76%", "+0.71  |  79%", "+0.27  |  73%"]

    fig, axes = plt.subplots(2, 5, figsize=(11.2, 5.15))
    rows = [
        ("Gradient\nGuidance", tiles_g, sub_g),
        ("Noise Opt.\n(DSRL)",  tiles_n, sub_n),
    ]
    for r_idx, (row_lbl, tiles, subs) in enumerate(rows):
        for c_idx, idx in enumerate(pick):
            ax = axes[r_idx, c_idx]
            ax.imshow(tiles[idx])
            if r_idx == 0:
                ax.set_title(col_labels[c_idx], fontsize=12, fontweight="bold", color="#222222", pad=6)
            ax.set_xlabel(subs[c_idx], fontsize=9.2, color="#444444", labelpad=4)
            if c_idx == 0:
                ax.set_ylabel(row_lbl, fontsize=10.5, fontweight="bold", color="#222222", labelpad=8)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#E05A2B" if c_idx in (2, 3) else "#CCCCCC")
                sp.set_linewidth(2.2 if c_idx in (2, 3) else 0.9)

    plt.tight_layout(w_pad=0.8, h_pad=1.0)
    for d in (OUT_DIR, SLIDES_DIR, ART_DIR):
        p = os.path.join(d, "slide_image_strip.png")
        fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
        print("Saved:", p)
    plt.close(fig)


def make_clean_pareto():
    """Minimalist title-free DiT-XL-2-256 (n=64) Dual-Objective Pareto: Guidance + Fair Image DSRL + Best-of-N."""
    base_dir = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs"

    # Load DiT guidance (prod_dual, lam=16) and Best-of-N (prod_dual, N=16)
    g_grp = defaultdict(list)
    b_grp = defaultdict(list)
    with open(f"{base_dir}/prod_dual/results.csv") as f:
        for r in csv.DictReader(f):
            if r["method"] == "base":
                g_grp[-1].append((-float(r["proxy_energy"]), float(r["cn_src_prob"]) * 100.0))
            elif r["method"] == "guidance" and r["condition"].endswith("_l16.0"):
                g_grp[int(r["k"])].append((-float(r["proxy_energy"]), float(r["cn_src_prob"]) * 100.0))
            elif r["method"] == "best_of_n" and r["condition"].endswith(":8"):
                b_grp[int(r["k"])].append((-float(r["proxy_energy"]), float(r["cn_src_prob"]) * 100.0))

    # Load Fair Image DSRL (prod_dsrl_fair, dual_warm)
    d_grp = defaultdict(list)
    with open(f"{base_dir}/prod_dsrl_fair/dsrl_results.csv") as f:
        for r in csv.DictReader(f):
            if r["task"] == "dual_warm":
                d_grp[int(r["k"])].append((-float(r["proxy_energy"]), float(r["cn_src_prob"]) * 100.0))

    def mean_xy(lst):
        a = np.array(lst, dtype=float)
        return a[:, 0].mean(), a[:, 1].mean()

    bx, by = mean_xy(g_grp[-1])
    ks = [0, 4, 8, 12, 16, 19]
    gx, gy = zip(*[mean_xy(g_grp[k]) for k in ks])
    dx, dy = zip(*[mean_xy(d_grp[k]) for k in ks])
    nx, ny = zip(*[mean_xy(b_grp[k]) for k in ks])

    fig, ax = plt.subplots(figsize=(6.6, 4.4))

    ax.plot(gx, gy, color="#4A6FA5", marker="s", markersize=7, lw=2.3, label="Gradient Guidance", zorder=3)
    ax.plot(dx, dy, color="#E05A2B", marker="o", markersize=7, lw=2.3, label="Image DSRL (Black-Box RL)", zorder=4)
    ax.plot(nx, ny, color="#2A8C7A", marker="^", markersize=7.5, lw=2.3, label="Best-of-N (N = 8)", zorder=4)
    ax.scatter([bx], [by], color="#111111", marker="*", s=160, zorder=5, label="Unsteered Base")

    # Clean non-overlapping t annotations
    g_off = {0: (-6, -15), 4: (8, -10), 8: (8, 4), 12: (5, -14), 19: (-34, -8)}
    for k, x, y in zip(ks, gx, gy):
        if k in g_off:
            ox, oy = g_off[k]
            ax.annotate(f"t={k}", (x, y), textcoords="offset points", xytext=(ox, oy),
                        fontsize=9.2, fontweight="bold", color="#355582")

    d_off = {0: (-26, 8), 4: (-16, 9), 8: (8, -3), 12: (8, -8), 16: (-4, -17)}
    for k, x, y in zip(ks, dx, dy):
        if k in d_off:
            ox, oy = d_off[k]
            ax.annotate(f"t={k}", (x, y), textcoords="offset points", xytext=(ox, oy),
                        fontsize=9.2, fontweight="bold", color="#B8431B")

    n_off = {0: (6, 4), 4: (-8, 8), 8: (-8, 8)}
    for k, x, y in zip(ks, nx, ny):
        if k in n_off:
            ox, oy = n_off[k]
            ax.annotate(f"t={k}", (x, y), textcoords="offset points", xytext=(ox, oy),
                        fontsize=9.2, fontweight="bold", color="#1E6B5D")

    # Subtle "Better" arrow in top-right
    ax.annotate("Better ↗", xy=(1.22, 72), fontsize=10, fontweight="bold", color="#555555", ha="right")

    ax.set_xlabel("Style Reward: Warmth  mean(R − B)  →", fontsize=11, fontweight="medium", color="#333333", labelpad=8)
    ax.set_ylabel("Subject Intact: ConvNeXt Class (%)  →", fontsize=11, fontweight="medium", color="#333333", labelpad=8)
    ax.set_xlim(0.15, 1.32)
    ax.set_ylim(-4, 79)
    ax.set_yticks([0, 20, 40, 60])
    ax.set_yticklabels(["0%", "20%", "40%", "60%"], fontsize=10, color="#555555")
    ax.grid(True, linestyle="--", alpha=0.35, color="#AAAAAA", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CCCCCC")
    ax.spines["bottom"].set_color("#CCCCCC")
    ax.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=9.2,
              loc="center left", bbox_to_anchor=(0.01, 0.44))

    plt.tight_layout()
    latex_dir = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/latex_figures_final"
    for d, fname in [
        (OUT_DIR, "slide_image_pareto.png"),
        (SLIDES_DIR, "slide_image_pareto.png"),
        (ART_DIR, "slide_image_pareto.png"),
        (latex_dir, "22_image_pareto_dit.png"),
    ]:
        p = os.path.join(d, fname)
        fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
        print("Saved:", p)
    plt.close(fig)


if __name__ == "__main__":
    make_clean_strip()
    make_clean_pareto()
