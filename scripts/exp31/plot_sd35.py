"""Plot SD3.5-Medium (512x512, K=20 rectified flow, n=24) quantitative summary across all 3 tasks."""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp31_sd35_steering/runs"
OUT_PATHS = [
    "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/9_sd35/sd35_all_tasks_summary.png",
    "/n/home12/mgjacob/.gemini/antigravity/brain/52b0c2b0-7dc8-46cc-8ec7-3c149f4d703f/sd35_all_tasks_summary.png",
]

def load_task(folder):
    grp = defaultdict(list)
    with open(f"{BASE}/{folder}/results.csv") as f:
        for r in csv.DictReader(f):
            grp[(r["method"], r["condition"], int(r["k"]))].append(r)
    return grp

def ms(rs, col):
    a = np.array([float(r[col]) for r in rs], dtype=float)
    return a.mean(), a.std(ddof=1) / math.sqrt(len(a))

ks = [0, 4, 8, 12, 16, 19]

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))
plt.rcParams.update({"font.size": 10})

# Panel 1: SR4x PSNR vs k
g_sr = load_task("prod_sr4x")
ax = axes[0]
base_psnr = ms(g_sr[("base", "base", -1)], "psnr")[0]
ax.axhline(base_psnr, color="gray", ls=":", lw=1.3, label=f"Base ({base_psnr:.1f} dB)")

for meth, pref, lbl, col, mk, ls in [
    ("noise_opt", "opt_k{k}_c0.8", "Bounded Noise Opt (c=0.8)", "#d94801", "o", "-"),
    ("guidance", "g1_k{k}_l40", "Single-Step Guidance (λ=40)", "#2171b5", "s", "--"),
    ("best_of_n", "b{k}_N8", "Best-of-N (N=8)", "#238b45", "^", "-."),
]:
    ys, es = zip(*[ms(g_sr[(meth, pref.format(k=k), k)], "psnr") for k in ks])
    ax.errorbar(ks, ys, yerr=es, label=lbl, color=col, marker=mk, ls=ls, lw=2.1, capsize=3)

# 4-step window guidance overlay
w_ks = [1.5, 5.5, 9.5, 13.5, 17.5]
w_names = ["win_0_3", "win_4_7", "win_8_11", "win_12_15", "win_16_19"]
w_starts = [0, 4, 8, 12, 16]
wys, wes = zip(*[ms(g_sr[("guidance_win", wn, ws)], "psnr") for wn, ws in zip(w_names, w_starts)])
ax.errorbar(w_ks, wys, yerr=wes, label="4-Step Window Guidance", color="#6a51a3", marker="D", ls="-", lw=1.8, capsize=3)

ax.set_title("4× Super-Resolution (512×512, n = 24)", fontweight="bold")
ax.set_xlabel("Steering step k (0 = pure noise, 19 = last flow step)")
ax.set_ylabel("PSNR vs. Unseen Ground Truth (dB)")
ax.set_xticks(ks)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.2, frameon=True, loc="lower right")

# Panel 2: Redirect Proxy Hacking (ResNet-50) vs True Transfer (ConvNeXt-Base)
g_red = load_task("prod_redirect")
ax = axes[1]
rn_y, rn_e = zip(*[tuple(v * 100 for v in ms(g_red[("noise_opt", f"opt_k{k}_c0.8", k)], "rn_tgt_prob")) for k in ks])
cn_y, cn_e = zip(*[tuple(v * 100 for v in ms(g_red[("noise_opt", f"opt_k{k}_c0.8", k)], "cn_tgt_prob")) for k in ks])
ax.errorbar(ks, rn_y, yerr=rn_e, label="Proxy ResNet-50 (optimized)", color="#e6550d", marker="o", ls="--", lw=2.2, capsize=3)
ax.errorbar(ks, cn_y, yerr=cn_e, label="Held-out ConvNeXt-Base (true)", color="#08519c", marker="s", ls="-", lw=2.4, capsize=3)
ax.annotate("Proxy hacking!\n(70.9% RN vs 2.8% CN)", xy=(16, 70.9), xytext=(7.2, 58),
            arrowprops=dict(arrowstyle="->", color="#a63603", lw=1.3), fontsize=8.5, color="#a63603", fontweight="bold")
ax.annotate("True peak\n(k=8: 6.4%)", xy=(8, 6.4), xytext=(2.5, 22),
            arrowprops=dict(arrowstyle="->", color="#08519c", lw=1.3), fontsize=8.5, color="#08519c", fontweight="bold")
ax.set_title("Semantic Redirect: Proxy Hacking vs. True (n = 24)", fontweight="bold")
ax.set_xlabel("Steering step k (0 = pure noise, 19 = last flow step)")
ax.set_ylabel("Target Class Probability (%)")
ax.set_xticks(ks)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, frameon=True, loc="upper left")

# Panel 3: Dual Objective Pareto Frontier (Warmth vs Subject Class Integrity)
g_du = load_task("prod_dual")
ax = axes[2]
bw, _ = ms(g_du[("base", "base", -1)], "warmth")
bc, _ = ms(g_du[("base", "base", -1)], "cn_src_prob")
ax.scatter([bw], [bc * 100], s=90, color="black", marker="*", zorder=6, label="Base (unsteered)")

for meth, pref, lbl, col, mk in [
    ("noise_opt", "opt_k{k}_c0.8", "Bounded Noise Opt (c=0.8)", "#d94801", "o"),
    ("guidance", "g1_k{k}_l35", "Single-Step Guidance (λ=35)", "#2171b5", "s"),
]:
    xs = [ms(g_du[(meth, pref.format(k=k), k)], "warmth")[0] for k in ks]
    ys = [ms(g_du[(meth, pref.format(k=k), k)], "cn_src_prob")[0] * 100 for k in ks]
    ax.plot(xs, ys, color=col, marker=mk, lw=2.0, markersize=6, label=lbl)
    for k, x, y in zip(ks, xs, ys):
        if k in (0, 4, 8, 12, 19):
            dx, dy = (6, -10) if (meth == "noise_opt" and k == 8) else (5, 5)
            ax.annotate(f"k{k}", (x, y), textcoords="offset points", xytext=(dx, dy), fontsize=8.2, color=col, fontweight="bold")

ax.set_title("Dual Objective: Warmth vs. Subject Intact (n = 24)", fontweight="bold")
ax.set_xlabel("Golden-Hour Warmth  mean(R − B)  →")
ax.set_ylabel("Subject Class Intact (ConvNeXt %)  →")
ax.set_xlim(-0.85, 1.05)
ax.set_ylim(0, 72)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.2, frameon=True, loc="lower left")

fig.suptitle("SD3.5-Medium (512×512, K = 20 Rectified Flow, n = 24): Intermediate k = 4–12 Dominates Across All Tasks", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])

for p in OUT_PATHS:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=180, bbox_inches="tight")
    print("Saved:", p)
