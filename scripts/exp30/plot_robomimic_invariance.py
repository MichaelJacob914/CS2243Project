"""Matching minimalist 3-bar chart for Robomimic DPPO Diffusion Policies (square, transport, can)."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

JSON_PATH = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/figures/exp30/noise_invariance.json"
OUT_PATHS = [
    "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/8_images/slide_robomimic_invariance.png",
    "/n/home12/mgjacob/.gemini/antigravity/brain/52b0c2b0-7dc8-46cc-8ec7-3c149f4d703f/slide_robomimic_invariance.png",
]

d = json.load(open(JSON_PATH))

labels = [
    "Square\n(28D chunk)",
    "Transport\n(112D chunk)",
    "Can\n(28D chunk)",
]
vals = [
    d["square"]["r2_noise"] * 100.0,
    d["transport"]["r2_noise"] * 100.0,
    d["can"]["r2_noise"] * 100.0,
]
colors = ["#4A6FA5", "#4A6FA5", "#4A6FA5"]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CCCCCC",
    "axes.linewidth": 0.9,
})

fig, ax = plt.subplots(figsize=(6.4, 4.4))
x = np.arange(len(labels))
ax.bar(x, vals, width=0.52, color=colors, edgecolor="none", zorder=3)
ax.bar(x, [100 - v for v in vals], bottom=vals, width=0.52, color="#F0F2F5", edgecolor="none", zorder=2)

for xi, v in zip(x, vals):
    ax.text(xi, v + 2.8, f"{v:.1f}%", ha="center", va="bottom",
            fontsize=14, fontweight="bold", color="#222222")

ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=11.5, fontweight="medium", color="#222222")
ax.set_ylabel(r"Output Variance Driven by Noise $x_T$ (%)", fontsize=11, fontweight="medium", color="#333333", labelpad=8)
ax.set_ylim(0, 100)
ax.set_yticks([0, 25, 50, 75, 100])
ax.set_yticklabels(["0%", "25%", "50%", "75%", "100%"], fontsize=10, color="#555555")
ax.yaxis.grid(True, linestyle="--", alpha=0.35, color="#AAAAAA", zorder=0)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_color("#CCCCCC")
ax.spines["bottom"].set_color("#CCCCCC")
ax.tick_params(axis="x", length=0, pad=8)
ax.tick_params(axis="y", color="#CCCCCC")

plt.tight_layout()
for p in OUT_PATHS:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=220, bbox_inches="tight", facecolor="white")
    print("Saved:", p)
