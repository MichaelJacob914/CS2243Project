"""Clean, minimal, title-free 6-bar presentation figure:
Noise-Driven Output Variance (R^2_noise) across VLAs (pi0, pi0.5),
single-task Robomimic DPPO policies (Square, Transport, Can), and DiT-XL-2-256.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

JSON_PATH = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/figures/exp30/noise_invariance.json"
OUT_PATHS = [
    "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/8_images/noise_invariance_spectrum.png",
    "/n/home12/mgjacob/.gemini/antigravity/brain/52b0c2b0-7dc8-46cc-8ec7-3c149f4d703f/noise_invariance_spectrum.png",
]

d = json.load(open(JSON_PATH))

labels = [
    "π0",
    "π0.5",
    "Square",
    "Transport",
    "Can",
    "DiT-XL\n(256×256)",
]
vals = [
    d["pi0_libero"]["exec"]["r2_noise"] * 100.0,
    d["pi05_libero"]["exec"]["r2_noise"] * 100.0,
    d["square"]["r2_noise"] * 100.0,
    d["transport"]["r2_noise"] * 100.0,
    d["can"]["r2_noise"] * 100.0,
    d["dit_xl_256"]["latent"]["r2_noise"] * 100.0,
]
colors = ["#2E4C7D", "#2E4C7D", "#6C92C4", "#6C92C4", "#6C92C4", "#E05A2B"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})

fig, ax = plt.subplots(figsize=(8.2, 4.4))
x = np.array([0.0, 1.0, 2.3, 3.3, 4.3, 5.6])
w = 0.62

ax.bar(x, vals, width=w, color=colors, edgecolor="none", zorder=3)
ax.bar(x, [100 - v for v in vals], bottom=vals, width=w, color="#F0F2F5", edgecolor="none", zorder=2)

for xi, v in zip(x, vals):
    ax.text(xi, v + 2.5, f"{v:.1f}%", ha="center", va="bottom",
            fontsize=12.5, fontweight="bold", color="#222222")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11, fontweight="medium", color="#222222")
ax.set_ylabel(r"Output Variance Driven by Noise $x_T$ (%)", fontsize=11, fontweight="medium", color="#333333", labelpad=8)
ax.set_ylim(0, 102)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=10, color="#555555")
ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#AAAAAA", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(axis="x", length=0, pad=8)
ax.tick_params(axis="y", color="#CCCCCC")

legend_handles = [
    Patch(facecolor="#2E4C7D", label="Multi-task VLAs (LIBERO)"),
    Patch(facecolor="#6C92C4", label="Single-task Diffusion Policies (Robomimic)"),
    Patch(facecolor="#E05A2B", label="Class-cond. Image Diffusion"),
]
ax.legend(handles=legend_handles, frameon=True, facecolor="white", edgecolor="#E0E0E0",
          fontsize=9.5, loc="upper left")

plt.tight_layout()
for p in OUT_PATHS:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    print("Saved:", p)
