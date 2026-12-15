"""Plot the 4-bound (c in {0.25, 0.5, 1.0, 2.0}) DiT-XL-2-256 noise_opt sweep (n=64)."""
import csv
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE_DIR = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs"
OUT_PATHS = [
    "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/8_images/image_bound_sweep.png",
    "/n/home12/mgjacob/.gemini/antigravity/brain/52b0c2b0-7dc8-46cc-8ec7-3c149f4d703f/image_bound_sweep.png",
]

rows = []
with open(f"{BASE_DIR}/prod_tight_bounds/tight_bounds.csv") as f:
    for r in csv.DictReader(f):
        rows.append(dict(
            task=r["task"], k=int(r["k"]), c=float(r["bound_c"]),
            cn_tgt=float(r["cn_tgt_prob"]) if r["cn_tgt_prob"] != "" else None,
            cn_src=float(r["cn_src_prob"]) if r["cn_src_prob"] != "" else None,
            psnr=float(r["psnr"]) if r["psnr"] != "" else None,
        ))

for task, fname in [("redirect", "prod_redirect/results.csv"), ("sr4x", "prod_sr4x/results.csv")]:
    with open(f"{BASE_DIR}/{fname}") as f:
        for r in csv.DictReader(f):
            if r["method"] == "noise_opt":
                c_val = float(r["condition"].split("_c")[-1])
                rows.append(dict(
                    task=task, k=int(r["k"]), c=c_val,
                    cn_tgt=float(r["cn_tgt_prob"]) if r["cn_tgt_prob"] != "" else None,
                    cn_src=float(r["cn_src_prob"]) if r["cn_src_prob"] != "" else None,
                    psnr=float(r["psnr"]) if r["psnr"] != "" else None,
                ))

def agg(task, key):
    grp = defaultdict(list)
    for r in rows:
        if r["task"] == task and r[key] is not None:
            grp[(r["c"], r["k"])].append(r[key])
    out = {}
    for (c, k), vals in grp.items():
        a = np.array(vals, dtype=float)
        out[(c, k)] = (a.mean(), a.std(ddof=1) / math.sqrt(len(a)))
    return out

ks = [0, 4, 8, 12, 16, 19]
bounds = [0.25, 0.5, 1.0, 2.0]
colors = {0.25: "#9e9ac8", 0.5: "#6a51a3", 1.0: "#2171b5", 2.0: "#d94801"}
styles = {0.25: ":", 0.5: "--", 1.0: "-.", 2.0: "-"}
markers = {0.25: "v", 0.5: "s", 1.0: "^", 2.0: "o"}

fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
plt.rcParams.update({"font.size": 10})

# Top-left: Redirect CN_tgt
d_rt = agg("redirect", "cn_tgt")
ax = axes[0, 0]
for c in bounds:
    ys = [d_rt[(c, k)][0] * 100 for k in ks]
    es = [d_rt[(c, k)][1] * 100 for k in ks]
    ax.errorbar(ks, ys, yerr=es, label=f"c = {c}", color=colors[c], linestyle=styles[c], marker=markers[c], lw=2, capsize=3)
ax.set_title("Redirect: True Target Prob (ConvNeXt)", fontweight="bold")
ax.set_ylabel("ConvNeXt Target Prob (%)")
ax.grid(True, alpha=0.3)
ax.legend(title="Box bound w ∈ [−c, c]", frameon=True, fontsize=9)

# Top-right: SR4x PSNR
d_sp = agg("sr4x", "psnr")
ax = axes[0, 1]
for c in bounds:
    ys = [d_sp[(c, k)][0] for k in ks]
    es = [d_sp[(c, k)][1] for k in ks]
    ax.errorbar(ks, ys, yerr=es, label=f"c = {c}", color=colors[c], linestyle=styles[c], marker=markers[c], lw=2, capsize=3)
ax.axhline(9.06, color="gray", linestyle=":", lw=1.2, label="Unsteered base (9.06 dB)")
ax.set_title("4× Super-Resolution: PSNR (dB)", fontweight="bold")
ax.set_ylabel("PSNR (dB)")
ax.grid(True, alpha=0.3)
ax.legend(frameon=True, fontsize=9)

# Bottom-left: Redirect CN_src (manifold integrity)
d_rs = agg("redirect", "cn_src")
ax = axes[1, 0]
for c in bounds:
    ys = [d_rs[(c, k)][0] * 100 for k in ks]
    es = [d_rs[(c, k)][1] * 100 for k in ks]
    ax.errorbar(ks, ys, yerr=es, label=f"c = {c}", color=colors[c], linestyle=styles[c], marker=markers[c], lw=2, capsize=3)
ax.axhspan(0, 5, color="red", alpha=0.08)
ax.text(0.5, 6.5, "Variance collapse (c < 1 at early k)", color="#a50f15", fontsize=8.5, fontweight="bold")
ax.set_title("Redirect: Source Class Integrity (ConvNeXt)", fontweight="bold")
ax.set_xlabel("Steering step k (0 = noisiest, 19 = last DDIM step)")
ax.set_ylabel("ConvNeXt Source Prob (%)")
ax.set_xticks(ks)
ax.grid(True, alpha=0.3)

# Bottom-right: SR4x CN_src (manifold integrity)
d_ss = agg("sr4x", "cn_src")
ax = axes[1, 1]
for c in bounds:
    ys = [d_ss[(c, k)][0] * 100 for k in ks]
    es = [d_ss[(c, k)][1] * 100 for k in ks]
    ax.errorbar(ks, ys, yerr=es, label=f"c = {c}", color=colors[c], linestyle=styles[c], marker=markers[c], lw=2, capsize=3)
ax.axhspan(0, 5, color="red", alpha=0.08)
ax.text(0.5, 6.5, "Gray-blob collapse (high PSNR, 0.1–2% class!)", color="#a50f15", fontsize=8.5, fontweight="bold")
ax.set_title("4× Super-Resolution: Image Class Integrity (ConvNeXt)", fontweight="bold")
ax.set_xlabel("Steering step k (0 = noisiest, 19 = last DDIM step)")
ax.set_ylabel("ConvNeXt Source Prob (%)")
ax.set_xticks(ks)
ax.grid(True, alpha=0.3)

fig.suptitle("DiT-XL-2-256 Bounded Noise Optimization (n = 64): Effect of Box Bound c ∈ {0.25, 0.5, 1.0, 2.0}", fontsize=12.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.96])

for p in OUT_PATHS:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=180)
    print("Saved:", p)
