"""Analyze exp30 DiT-XL-2-256 production CSVs and generate publication-ready comparison figures.

Outputs:
  - figures/exp30/summary.txt
  - report/presentation-assets-2026-12-09/8_images/image_authority_vs_robotics.png
  - report/presentation-assets-2026-12-09/8_images/image_dual_objective_pareto.png
  - report/presentation-assets-2026-12-09/8_images/image_sr4x_all_methods.png
  - report/presentation-assets-2026-12-09/8_images/image_redirect_hacking_vs_true.png
"""

from __future__ import annotations

import collections
import csv
import json
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

RUNS = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs"
CHARLES_AUTH = "/n/home12/mgjacob/CS2243Project-charles/report/assets/data/fig3a_authority.json"
OUT_FIGS = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/8_images"
OUT_TXT = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/figures/exp30/summary.txt"

INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
C_BLUE, C_ORG, C_GRN, C_RED, C_PURP = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"


def style_ax(ax, grid_axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#9ca3af")
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8.5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def mean_se(vals):
    m = statistics.mean(vals)
    se = statistics.stdev(vals) / (len(vals) ** 0.5) if len(vals) > 1 else 0.0
    return m, se


def group_by(rows, keys):
    out = collections.defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def plot_authority(auth_rows):
    by_k = group_by(auth_rows, ["k"])
    ks = sorted(int(k[0]) for k in by_k)
    knorm = [k / 19.0 for k in ks]

    lat_m = [statistics.mean(float(r["latent_std"]) for r in by_k[(str(k),)]) for k in ks]
    pix_m = [statistics.mean(float(r["pixel_std"]) for r in by_k[(str(k),)]) for k in ks]
    fea_m = [statistics.mean(float(r["feat_std"]) for r in by_k[(str(k),)]) for k in ks]

    lat_r = [v / lat_m[0] * 100.0 for v in lat_m]
    pix_r = [v / pix_m[0] * 100.0 for v in pix_m]
    fea_r = [v / fea_m[0] * 100.0 for v in fea_m]

    # Robotics authority from Charles's fig3a_authority.json
    c_data = json.load(open(CHARLES_AUTH))["rows"]
    rob = collections.defaultdict(list)
    for r in c_data:
        rob[r["task"]].append((r["k_norm"], r["action_std"]))

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    style_ax(ax, grid_axis="y")

    # Robotics curves (dashed, muted)
    for task, lbl, col in [
        ("can", "Robotics: can (28D action, K=8)", "#9ca3af"),
        ("square", "Robotics: square (28D action, K=8)", "#6b7280"),
        ("transport", "Robotics: transport (112D action, K=20)", "#374151"),
    ]:
        pts = sorted(rob[task])
        xs = [p[0] for p in pts]
        ys = [p[1] / pts[0][1] * 100.0 for p in pts]
        ax.plot(xs, ys, linestyle="--", linewidth=1.8, color=col, marker="s", markersize=4, label=lbl)

    # Image curves (solid, vibrant)
    ax.plot(knorm, lat_r, color=C_BLUE, linewidth=2.4, marker="o", markersize=5.5,
            label="Image DiT-XL-2: latent spread (4,096D, K=20)")
    ax.plot(knorm, pix_r, color=C_RED, linewidth=2.2, marker="^", markersize=5.5,
            label="Image DiT-XL-2: RGB pixel spread (196,608D)")
    ax.plot(knorm, fea_r, color=C_GRN, linewidth=2.0, marker="D", markersize=4.5,
            label="Image DiT-XL-2: ConvNeXt feature spread")

    ax.annotate(f"Robotics last step:\n14–27%", xy=(1.0, 14.0), xytext=(0.68, 30),
                arrowprops=dict(arrowstyle="->", color="#374151", lw=1.0),
                fontsize=8, color="#374151", fontweight="bold")
    ax.annotate(f"Image last step:\n{lat_r[-1]:.1f}% latent / {pix_r[-1]:.1f}% pixel",
                xy=(1.0, lat_r[-1]), xytext=(0.56, 7),
                arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.0),
                fontsize=8, color=C_BLUE, fontweight="bold")

    ax.set_xlabel("Normalized denoising step  k / (K − 1)  (0 = pure noise, 1 = last step)", fontsize=9, color=INK)
    ax.set_ylabel("Remaining authority (% of k = 0 std)", fontsize=9, color=INK)
    ax.set_ylim(-3, 125)
    ax.set_title("Dimensionality contrast: high-dim image diffusion collapses to ~1–2% authority at k = K−1\n"
                 "(while low-dim robotic action chunks retain 14–27% authority at the last step)",
                 fontsize=9.6, fontweight="bold", color=INK, loc="left", pad=8)
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "image_authority_vs_robotics.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return ks, lat_r, pix_r, fea_r


def plot_dual_warm(rows):
    by_mc = group_by(rows, ["method", "condition"])
    base_e = -statistics.mean(float(r["proxy_energy"]) for r in by_mc[("base", "base")])
    base_cn = statistics.mean(float(r["cn_src_prob"]) for r in by_mc[("base", "base")])

    ks = sorted({int(r["k"]) for r in rows if r["method"] == "guidance" and r["condition"].endswith("_l16.0")})
    g_e, g_e_se, g_cn, g_cn_se = [], [], [], []
    for k in ks:
        rs = by_mc[("guidance", f"g_k{k}_l16.0")]
        m1, s1 = mean_se([-float(r["proxy_energy"]) for r in rs])
        m2, s2 = mean_se([float(r["cn_src_prob"]) for r in rs])
        g_e.append(m1); g_e_se.append(s1); g_cn.append(m2); g_cn_se.append(s2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1))

    # Panel A: single-step guidance vs k (dual y-axis)
    style_ax(ax1, grid_axis="y")
    ax1.errorbar(ks, g_e, yerr=g_e_se, color=C_ORG, linewidth=2.2, marker="o", capsize=2.5,
                 label="Secondary objective: warmth + contrast (−E)")
    ax1.axhline(base_e, color=C_ORG, linestyle=":", linewidth=1.1, alpha=0.8)
    ax1.set_xlabel("Steering step k (K = 20 DDIM)", fontsize=9, color=INK)
    ax1.set_ylabel("Secondary objective (−E_warm, higher = better)", fontsize=8.5, color=C_ORG)
    ax1.tick_params(axis="y", labelcolor=C_ORG)

    ax1b = ax1.twinx()
    ax1b.spines["top"].set_visible(False)
    ax1b.errorbar(ks, [v * 100 for v in g_cn], yerr=[v * 100 for v in g_cn_se],
                  color=C_BLUE, linewidth=2.2, linestyle="--", marker="s", capsize=2.5,
                  label="Hard constraint: ConvNeXt base-class prob (%)")
    ax1b.axhline(base_cn * 100, color=C_BLUE, linestyle=":", linewidth=1.1, alpha=0.8)
    ax1b.set_ylabel("Hard constraint: ConvNeXt class prob (%)", fontsize=8.5, color=C_BLUE)
    ax1b.tick_params(axis="y", labelcolor=C_BLUE, labelsize=8.5)
    ax1b.set_ylim(-2, 75)
    ax1.set_title("a. Single-step guidance vs. k (lam = 16)", fontsize=9.2, fontweight="bold", color=INK, loc="left")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7.5, loc="lower right")

    # Panel B: Pareto scatter across windows, single-step, BoN, noise_opt
    style_ax(ax2, grid_axis="both")
    ax2.scatter([base_e], [base_cn * 100], s=80, color="#111827", marker="*", zorder=5, label="Base (unsteered)")

    win_order = ["win_0_3", "win_4_7", "win_8_11", "win_12_15", "win_16_19", "win_10_19", "all_0_19", "all_0_19_strong"]
    win_offsets = {
        "win_0_3": (5, 4),
        "win_4_7": (5, 4),
        "win_8_11": (5, 4),
        "win_12_15": (-18, -13),
        "win_16_19": (-36, 4),
        "win_10_19": (6, 4),
        "all_0_19": (6, 4),
        "all_0_19_strong": (6, 4),
    }
    for wn in win_order:
        if ("guidance_win", wn) not in by_mc:
            continue
        rs = by_mc[("guidance_win", wn)]
        xe = statistics.mean(-float(r["proxy_energy"]) for r in rs)
        yc = statistics.mean(float(r["cn_src_prob"]) for r in rs) * 100
        col = C_GRN if wn in ("win_4_7", "win_8_11", "win_12_15") else (C_RED if "all" in wn else C_BLUE)
        ax2.scatter([xe], [yc], s=65, color=col, edgecolor="white", linewidth=0.8, zorder=4)
        ax2.annotate(wn.replace("win_", "k").replace("_", "–").replace("all–0–19", "all"),
                     (xe, yc), xytext=win_offsets.get(wn, (4, 4)), textcoords="offset points",
                     fontsize=7.2, color=col, fontweight="bold")

    # Best-of-N (N=16) points
    bon_xs, bon_ys = [], []
    for k in ks:
        if ("best_of_n", f"b{k}:16") in by_mc:
            rs = by_mc[("best_of_n", f"b{k}:16")]
            bon_xs.append(statistics.mean(-float(r["proxy_energy"]) for r in rs))
            bon_ys.append(statistics.mean(float(r["cn_src_prob"]) for r in rs) * 100)
    ax2.scatter(bon_xs, bon_ys, s=30, color=C_PURP, marker="D", alpha=0.75, label="Best-of-N (N=16, all k)")

    ax2.set_xlabel("Secondary objective (−E_warm, higher = better)", fontsize=9, color=INK)
    ax2.set_ylabel("Hard constraint: ConvNeXt class prob (%)", fontsize=9, color=INK)
    ax2.set_title("b. Dual-objective Pareto frontier (top-right = best)", fontsize=9.2, fontweight="bold", color=INK, loc="left")
    ax2.legend(frameon=False, fontsize=7.8, loc="lower left")

    fig.suptitle("DiT-XL-2-256 Dual-Objective Steering (64 images): maximize warmth/contrast while keeping ImageNet class intact\n"
                 "Early k destroys the class; late k barely moves style; intermediate k (k4–15) dominates the Pareto frontier",
                 fontsize=9.5, fontweight="bold", color=INK, x=0.01, ha="left", y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "image_dual_objective_pareto.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_sr4x(rows):
    by_mc = group_by(rows, ["method", "condition"])
    base_psnr = statistics.mean(float(r["psnr"]) for r in by_mc[("base", "base")])
    ks = sorted({int(r["k"]) for r in rows if r["method"] == "renoise"})
    opt_ks = sorted({int(r["k"]) for r in rows if r["method"] == "noise_opt"})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.8), sharey=True)

    # Panel A: Best-of-N + Re-noise
    style_ax(ax1, grid_axis="y")
    rn_m = [statistics.mean(float(r["psnr"]) for r in by_mc[("renoise", f"r{k}")]) for k in ks]
    ax1.plot(ks, rn_m, color=MUTED, linestyle="--", linewidth=1.6, marker="x", label="Re-noise only (N=1)")
    for n, col in [(2, C_ORG), (4, C_GRN), (8, C_BLUE), (16, C_PURP)]:
        if ("best_of_n", f"b{ks[0]}:{n}") not in by_mc:
            continue
        ms = [statistics.mean(float(r["psnr"]) for r in by_mc[("best_of_n", f"b{k}:{n}")]) for k in ks]
        ax1.plot(ks, ms, color=col, linewidth=2.0, marker="o", markersize=4.5, label=f"Best-of-N (N={n})")
    ax1.axhline(base_psnr, color="#9ca3af", linestyle=":", linewidth=1.0)
    ax1.set_xlabel("Steering step k", fontsize=8.8)
    ax1.set_ylabel("Reconstruction PSNR (dB, higher = better)", fontsize=9)
    ax1.set_title("a. Best-of-N (select) vs. k", fontsize=9.2, fontweight="bold", loc="left")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Panel B: Gradient guidance (single-step + 4-step windows)
    style_ax(ax2, grid_axis="y")
    for lam, col, ls in [(8.0, C_ORG, "--"), (16.0, C_BLUE, "-")]:
        ms = [statistics.mean(float(r["psnr"]) for r in by_mc[("guidance", f"g_k{k}_l{lam}")]) for k in ks]
        ax2.plot(ks, ms, color=col, linestyle=ls, linewidth=2.0, marker="o", markersize=4.5,
                 label=f"1-step guidance (lam={int(lam)})")
    win_centers = [1.5, 5.5, 9.5, 13.5, 17.5]
    win_names = ["win_0_3", "win_4_7", "win_8_11", "win_12_15", "win_16_19"]
    wms = [statistics.mean(float(r["psnr"]) for r in by_mc[("guidance_win", w)]) for w in win_names]
    ax2.plot(win_centers, wms, color=C_RED, linewidth=2.4, marker="s", markersize=6, label="4-step window (budget=16)")
    all_m = statistics.mean(float(r["psnr"]) for r in by_mc[("guidance_win", "all_0_19")])
    ax2.axhline(all_m, color=C_GRN, linestyle="-.", linewidth=1.5, label=f"All 20 steps (budget=16): {all_m:.1f} dB")
    ax2.set_xlabel("Steering step k (window center)", fontsize=8.8)
    ax2.set_title("b. Gradient guidance (DPS) vs. k", fontsize=9.2, fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=7.3, loc="lower right")

    # Panel C: Bounded noise optimization
    style_ax(ax3, grid_axis="y")
    for c, col, ls in [(1.0, C_ORG, "--"), (2.0, C_BLUE, "-")]:
        if ("noise_opt", f"opt_k{opt_ks[0]}_c{c}") not in by_mc:
            continue
        ms = [statistics.mean(float(r["psnr"]) for r in by_mc[("noise_opt", f"opt_k{k}_c{c}")]) for k in opt_ks]
        ax3.plot(opt_ks, ms, color=col, linestyle=ls, linewidth=2.2, marker="o", markersize=5.5,
                 label=f"Noise opt (bound c={c})")
    ax3.axhline(base_psnr, color="#9ca3af", linestyle=":", linewidth=1.0, label=f"Base: {base_psnr:.1f} dB")
    ax3.set_xlabel("Steering step k", fontsize=8.8)
    ax3.set_title("c. Bounded noise opt (DNO) vs. k", fontsize=9.2, fontweight="bold", loc="left")
    ax3.legend(frameon=False, fontsize=7.8, loc="lower left")

    fig.suptitle("DiT-XL-2-256 4× Super-Resolution (64 images, K = 20 DDIM, aligned physical likelihood)\n"
                 "Intermediate k peaks across 4-step window guidance and bounded noise optimization; aligned Best-of-N peaks early",
                 fontsize=9.6, fontweight="bold", color=INK, x=0.01, ha="left", y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "image_sr4x_all_methods.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_redirect(rows):
    by_mc = group_by(rows, ["method", "condition"])
    ks = sorted({int(r["k"]) for r in rows if r["method"] == "guidance" and r["condition"].endswith("_l16.0")})
    opt_ks = sorted({int(r["k"]) for r in rows if r["method"] == "noise_opt"})

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # Panel A: 4-step window guidance (ResNet proxy vs held-out ConvNeXt)
    style_ax(ax1, grid_axis="y")
    wnames = ["win_0_3", "win_4_7", "win_8_11", "win_12_15", "win_16_19", "win_10_19", "all_0_19"]
    xlbls = ["k0–3", "k4–7", "k8–11", "k12–15", "k16–19", "k10–19\n(DPS ½)", "All\n0–19"]
    rn_v = [statistics.mean(float(r["rn_tgt_prob"]) for r in by_mc[("guidance_win", w)]) * 100 for w in wnames]
    cn_v = [statistics.mean(float(r["cn_tgt_prob"]) for r in by_mc[("guidance_win", w)]) * 100 for w in wnames]
    x = np.arange(len(wnames))
    w = 0.36
    ax1.bar(x - w / 2, rn_v, width=w, color=C_ORG, alpha=0.85, label="Proxy (ResNet-50)")
    ax1.bar(x + w / 2, cn_v, width=w, color=C_BLUE, label="Held-out (ConvNeXt)")
    ax1.set_xticks(x); ax1.set_xticklabels(xlbls, fontsize=7.5)
    ax1.set_ylabel("Target class probability (%)", fontsize=8.8)
    ax1.set_title("a. Window guidance (matched budget=16)", fontsize=9.0, fontweight="bold", loc="left")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper left")

    # Panel B: Best-of-N (N=16) vs k
    style_ax(ax2, grid_axis="y")
    rn_b = [statistics.mean(float(r["rn_tgt_prob"]) for r in by_mc[("best_of_n", f"b{k}:16")]) * 100 for k in ks]
    cn_b = [statistics.mean(float(r["cn_tgt_prob"]) for r in by_mc[("best_of_n", f"b{k}:16")]) * 100 for k in ks]
    ax2.plot(ks, rn_b, color=C_ORG, linestyle="--", linewidth=2.0, marker="s", markersize=4.5, label="Proxy (ResNet-50)")
    ax2.plot(ks, cn_b, color=C_BLUE, linewidth=2.2, marker="o", markersize=5, label="Held-out (ConvNeXt)")
    ax2.set_xlabel("Steering step k", fontsize=8.8)
    ax2.set_title("b. Best-of-N (N=16) vs. k", fontsize=9.0, fontweight="bold", loc="left")
    ax2.legend(frameon=False, fontsize=7.5)

    # Panel C: Bounded noise opt (c=2.0) vs k
    style_ax(ax3, grid_axis="y")
    rn_o = [statistics.mean(float(r["rn_tgt_prob"]) for r in by_mc[("noise_opt", f"opt_k{k}_c2.0")]) * 100 for k in opt_ks]
    cn_o = [statistics.mean(float(r["cn_tgt_prob"]) for r in by_mc[("noise_opt", f"opt_k{k}_c2.0")]) * 100 for k in opt_ks]
    ax3.plot(opt_ks, rn_o, color=C_ORG, linestyle="--", linewidth=2.0, marker="s", markersize=5, label="Proxy (ResNet-50)")
    ax3.plot(opt_ks, cn_o, color=C_BLUE, linewidth=2.2, marker="o", markersize=5.5, label="Held-out (ConvNeXt)")
    ax3.set_xlabel("Steering step k", fontsize=8.8)
    ax3.set_title("c. Bounded noise opt (c=2) vs. k", fontsize=9.0, fontweight="bold", loc="left")
    ax3.legend(frameon=False, fontsize=7.5)

    fig.suptitle("DiT-XL-2-256 Semantic Redirect (64 images, 8 ImageNet pairs): ResNet-50 proxy vs. independent ConvNeXt\n"
                 "Mid-to-late denoising (k10–19) beats all-steps guidance on held-out ConvNeXt while avoiding early off-manifold drift",
                 fontsize=9.5, fontweight="bold", color=INK, x=0.01, ha="left", y=1.04)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_FIGS, "image_redirect_hacking_vs_true.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT_FIGS, exist_ok=True)
    os.makedirs(os.path.dirname(OUT_TXT), exist_ok=True)

    auth_rows = load_csv(os.path.join(RUNS, "prod_redirect", "authority.csv"))
    red_rows = load_csv(os.path.join(RUNS, "prod_redirect", "results.csv"))
    sr_rows = load_csv(os.path.join(RUNS, "prod_sr4x", "results.csv"))
    dual_rows = load_csv(os.path.join(RUNS, "prod_dual", "results.csv"))

    ks_a, lat_r, pix_r, fea_r = plot_authority(auth_rows)
    plot_dual_warm(dual_rows)
    plot_sr4x(sr_rows)
    plot_redirect(red_rows)

    lines = ["# exp30 Production Summary (DiT-XL-2-256, K=20 DDIM, 64 images/task)\n"]
    lines.append("## Authority (% of k=0 std)")
    for k, lr, pr, fr in zip(ks_a, lat_r, pix_r, fea_r):
        lines.append(f"  k={k:2d}: latent={lr:5.1f}%  pixel={pr:5.1f}%  convnext_feat={fr:5.1f}%")

    for name, rows in [("redirect", red_rows), ("sr4x", sr_rows), ("dual_warm", dual_rows)]:
        lines.append(f"\n## Task: {name} (rows={len(rows)})")
        by_mc = group_by(rows, ["method", "condition"])
        for (m, c), rs in sorted(by_mc.items()):
            if name == "redirect":
                rn, _ = mean_se([float(r["rn_tgt_prob"]) for r in rs])
                cn, cn_se = mean_se([float(r["cn_tgt_prob"]) for r in rs])
                src, _ = mean_se([float(r["cn_src_prob"]) for r in rs])
                hit, _ = mean_se([float(r["cn_tgt_hit"]) for r in rs])
                lines.append(f"  {m:12s} {c:16s} n={len(rs):2d} | RN_tgt={rn:.3f} CN_tgt={cn:.3f}±{cn_se:.3f} CN_hit={hit:.3f} CN_src={src:.3f}")
            elif name == "sr4x":
                psnr, pse = mean_se([float(r["psnr"]) for r in rs])
                cn, _ = mean_se([float(r["cn_src_prob"]) for r in rs])
                obs, _ = mean_se([float(r["obs_mse"]) for r in rs])
                lines.append(f"  {m:12s} {c:16s} n={len(rs):2d} | PSNR={psnr:.2f}±{pse:.2f} CN_src={cn:.3f} obs_mse={obs:.5f}")
            else:
                ew, ese = mean_se([-float(r["proxy_energy"]) for r in rs])
                cn, cse = mean_se([float(r["cn_src_prob"]) for r in rs])
                mx, _ = mean_se([float(r["cn_max_prob"]) for r in rs])
                lines.append(f"  {m:12s} {c:16s} n={len(rs):2d} | -E_warm={ew:+.3f}±{ese:.3f} CN_src={cn:.3f}±{cse:.3f} CN_max={mx:.3f}")

    with open(OUT_TXT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Wrote", OUT_TXT, "and 4 figures to", OUT_FIGS)


if __name__ == "__main__":
    main()
