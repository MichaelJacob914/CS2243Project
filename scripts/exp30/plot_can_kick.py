"""Plot confound-free robomimic can tight-bound sweep (param=kick, xT_inputs=actor_noise_critic, 1M steps)."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_can_kick_bounds/adsrl/can"
OUT_PATHS = [
    "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/report/presentation-assets-2026-12-09/2_rl/can_kick_tight_bounds.png",
    "/n/home12/mgjacob/.gemini/antigravity/brain/52b0c2b0-7dc8-46cc-8ec7-3c149f4d703f/can_kick_tight_bounds.png",
]

ks = [0, 2, 4, 6]
bounds = ["0.25", "0.5"]
k_colors = {0: "#d94801", 2: "#2171b5", 4: "#238b45", 6: "#6a51a3"}

data = {}
for c in bounds:
    for k in ks:
        p = f"{BASE}/can_kick_c{c}_k{k}_s1/eval_summary.csv"
        steps, succ = [], []
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["mode"] == "det":
                    steps.append(int(r["env_steps"]) / 1e6)
                    succ.append(float(r["success"]) * 100.0)
        l3 = float(np.mean(succ[-3:]))
        data[(c, k)] = (np.array(steps), np.array(succ), l3)

fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
plt.rcParams.update({"font.size": 10})

# Panel 1: Final L3 success vs k
ax = axes[0]
for c, col, mk, ls in [("0.5", "#2171b5", "o", "-"), ("0.25", "#d94801", "s", "--")]:
    ys = [data[(c, k)][2] for k in ks]
    ax.plot(ks, ys, marker=mk, linestyle=ls, color=col, lw=2.3, markersize=7, label=f"Tight kick c = {c}")
    for k, y in zip(ks, ys):
        ax.annotate(f"{y:.1f}%", (k, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color=col, fontweight="bold")
ax.axhline(42.1, color="gray", linestyle=":", lw=1.3, label="Base policy (~42%)")
ax.set_title("Final L3 Success vs. Steering Step k", fontweight="bold")
ax.set_xlabel("Steering step k (K = 8)")
ax.set_ylabel("Deterministic Success (%, L3 mean)")
ax.set_xticks(ks)
ax.set_ylim(30, 105)
ax.grid(True, alpha=0.3)
ax.legend(frameon=True, fontsize=8.5, loc="lower left")

# Panel 2: Learning curves c = 0.50
ax = axes[1]
for k in ks:
    xs, ys, l3 = data[("0.5", k)]
    ax.plot(xs, ys, color=k_colors[k], lw=2.0, marker=".", markersize=5, label=f"k = {k} (L3 {l3:.1f}%)")
ax.axhline(42.1, color="gray", linestyle=":", lw=1.2)
ax.set_title("Learning Curves: c = 0.50 (1M steps)", fontweight="bold")
ax.set_xlabel("Environment steps (millions)")
ax.set_ylabel("Deterministic Success (%)")
ax.set_ylim(25, 102)
ax.grid(True, alpha=0.3)
ax.legend(frameon=True, fontsize=8.5, loc="lower right")

# Panel 3: Learning curves c = 0.25
ax = axes[2]
for k in ks:
    xs, ys, l3 = data[("0.25", k)]
    ax.plot(xs, ys, color=k_colors[k], lw=2.0, marker=".", markersize=5, label=f"k = {k} (L3 {l3:.1f}%)")
ax.axhline(42.1, color="gray", linestyle=":", lw=1.2)
ax.set_title("Learning Curves: c = 0.25 (1M steps)", fontweight="bold")
ax.set_xlabel("Environment steps (millions)")
ax.set_ylabel("Deterministic Success (%)")
ax.set_ylim(25, 102)
ax.grid(True, alpha=0.3)
ax.legend(frameon=True, fontsize=8.5, loc="upper left")

fig.suptitle("Robomimic Can — Confound-Free Tight Bounded Control (param=kick, x_T input-matched): k = 0 Wins Monotonically", fontsize=11.5, fontweight="bold")
plt.tight_layout(rect=[0, 0, 1, 0.94])

for p in OUT_PATHS:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    fig.savefig(p, dpi=180)
    print("Saved:", p)
