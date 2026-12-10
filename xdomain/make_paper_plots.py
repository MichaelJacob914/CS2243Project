"""Generate all result plots for the paper doc update."""
from __future__ import annotations
import json, os
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C = {"gait": "#2563eb", "fd": "#16a34a", "dfm": "#dc2626",
     "null": "#9ca3af", "warn": "#f59e0b", "mid": "#7c3aed"}

R = "/n/home08/mjammot/CS2243Project_adsrl/results"
OUT = "/n/home08/mjammot/CS2243Project_adsrl/results/xdomain"
os.makedirs(OUT, exist_ok=True)

def jl(path): return json.load(open(path))
def savefig(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"saved {p}"); return p

def avg_seeds(files, fn):
    """Average fn(d) over seed files."""
    vals = [fn(jl(f)) for f in files if os.path.exists(f)]
    return np.mean(vals, axis=0)

# ─── Load data ────────────────────────────────────────────────────────────────
gait_onset = [jl(f"{R}/motion/wave3/onset_s{s}.json") for s in range(3)]
gait_ret = [jl(f"{R}/motion/wave3/retention_s{s}.json") for s in range(3)]
gait_speed_rep = jl(f"{R}/motion/wave2/report3.json")

fdw = jl(f"{R}/geometry_framediff/windows.json")
fd_rg_rows = jl(f"{R}/geometry_framediff/sweep_rg.json")["rows"]
fd_hx_rows = jl(f"{R}/geometry_framediff/sweep_helix.json")["rows"]
fd_val = jl(f"{R}/geometry_framediff/validity.json")
fd_look_hx = jl(f"{R}/geometry_framediff/look_helix.json")

dfw = jl(f"{R}/sequence_dirichlet_fm/windows.json")
dfm_sweep = jl(f"{R}/sequence_dirichlet_fm/sweep.json")
dfm_mean = jl(f"{R}/sequence_dirichlet_fm/sweep_classgrad_mean.json")
dfm_samp = jl(f"{R}/sequence_dirichlet_fm/sweep_classgrad_sampled.json")

# ─── Fig 1: Decision windows ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
fig.suptitle("Figure 1  ·  Decision windows: when does each feature become fixed?",
             fontsize=11, y=1.02)

# Panel A: Gait
ax = axes[0]
g = gait_onset[0]["grids"]["standard"]
ks = np.array(g["decided"]["ks"]) / 50.0
feat_map = [
    ("speed", "Speed", "#1d4ed8"),
    ("peak_vgrf_bw", "Peak GRF", C["gait"]),
    ("forces", "Ground forces", "#60a5fa"),
    ("loading_rate_bw_s", "Loading rate", "#93c5fd"),
    ("fast", "Fine detail", "#bfdbfe"),
]
for feat, label, col in feat_map:
    vals = g["decided"][feat]
    opened = [1 - v for v in vals[:len(ks)]]
    ax.plot(ks[:len(opened)], opened, lw=2, color=col, label=label)
ax.axhline(0.5, color="black", lw=0.9, ls="--", alpha=0.3, label="_")
ax.set_xlabel("Step fraction", fontsize=9)
ax.set_ylabel("Fraction still open", fontsize=9)
ax.set_title("(a) GaitDynamics\n(1.5 s gait, 50 steps)", fontsize=9, pad=4)
ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.08); ax.grid(alpha=0.15)
ax.legend(fontsize=7, loc="lower left")

# Panel B: FrameDiff
ax = axes[1]
frac_fd = fdw["step_frac"]
feat_map_fd = [
    ("helix_proxy", "Helix content", C["fd"]),
    ("rg", "Radius of gyration", "#15803d"),
    ("helix_frac", "Helix fraction", "#4ade80"),
    ("ca_mae", "CA accuracy", "#bbf7d0"),
]
for feat, label, col in feat_map_fd:
    vals = fdw["features"][feat]["open"]
    capped = [min(max(v, 0), 1.2) for v in vals]
    ax.plot(frac_fd, capped, lw=2, color=col, label=label)
ax.axhline(0.5, color="black", lw=0.9, ls="--", alpha=0.3)
ax.set_xlabel("Step fraction", fontsize=9)
ax.set_title("(b) FrameDiff\n(100-residue protein backbone, 100 steps)", fontsize=9, pad=4)
ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.3); ax.grid(alpha=0.15)
ax.legend(fontsize=7, loc="lower left")

# Panel C: DFM
ax = axes[2]
frac_dfm = dfw["step_frac"]
feat_map_dfm = [
    ("gc", "GC content (linear)", C["dfm"]),
    ("sequence", "Sequence identity", "#b91c1c"),
    ("class_logp", "Class log-prob (nonlinear)", "#f87171"),
    ("pred_class", "Predicted class", "#fca5a5"),
]
for feat, label, col in feat_map_dfm:
    vals = dfw["features"][feat]["open"]
    capped = [min(max(v, 0), 1.4) for v in vals]
    ax.plot(frac_dfm, capped, lw=2, color=col, label=label)
ax.axhline(0.5, color="black", lw=0.9, ls="--", alpha=0.3)
ax.set_xlabel("Step fraction", fontsize=9)
ax.set_title("(c) Dirichlet FM\n(DNA enhancers, 99 steps)", fontsize=9, pad=4)
ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.5); ax.grid(alpha=0.15)
ax.legend(fontsize=7, loc="lower left")

savefig(fig, "fig1_decision_windows.png")

# ─── Fig 2: Steering hit vs window start ─────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
fig.suptitle("Figure 2  ·  Steering result depends on where in the chain guidance acts",
             fontsize=11, y=1.02)

# Panel A: Gait free sampling
ax = axes[0]
arms_by_step = defaultdict(list)
for d in gait_onset:
    for arm in d["grids"]["standard"]["arms"]:
        if arm["n_iter"] == 5 and abs(arm["scale"] - 16.0) < 0.01:
            arms_by_step[arm["step"]].append(arm)
steps = sorted(arms_by_step.keys())
sfrac = [k / 50 for k in steps]
hit_f = [np.mean([a["hit"] for a in arms_by_step[k]]) for k in steps]
hit_b = [np.mean([a["implied_hit"] for a in arms_by_step[k]]) for k in steps]
mc = [np.mean([a["motion_change"] for a in arms_by_step[k]]) for k in steps]
eff = [hb / m if m > 0.01 else float("nan") for hb, m in zip(hit_b, mc)]

ax.plot(sfrac, hit_f, "o-", color=C["gait"], lw=2, ms=5, label="Force channels")
ax.plot(sfrac, hit_b, "s--", color=C["gait"], lw=2, ms=5, alpha=0.7, label="Backed by motion")
ax.axvline(1/50, color=C["mid"], lw=1.5, ls=":", label="Decision midpoint (step 1)")
ax.axhline(0, color="black", lw=0.6, alpha=0.3)
ax.fill_between(sfrac, hit_b, hit_f, alpha=0.1, color=C["gait"])
ax.set_xlabel("Step fraction", fontsize=9)
ax.set_ylabel("Hit fraction", fontsize=9)
ax.set_title("(a) Gait force cap\n(free sampling, ×16, 5 pushes)", fontsize=9, pad=4)
ax.set_xlim(0, 1); ax.legend(fontsize=7); ax.grid(alpha=0.15)

# Panel B: FrameDiff Rg
ax = axes[1]
rg_by_k = defaultdict(list)
for r in fd_rg_rows:
    if r["k_frac"] is not None:
        rg_by_k[round(r["k_frac"], 3)].append(r)
k_fracs = sorted(rg_by_k.keys())
hit_rg_best = [max((r["rg_hit"] for r in rg_by_k[k] if r["rg_hit"] is not None), default=float("nan")) for k in k_fracs]
rmsd_rg = [float(np.mean([r["rmsd"] for r in rg_by_k[k] if r["rmsd"] is not None]) or float("nan")) for k in k_fracs]
fd_mid_rg = fdw["features"]["rg"]["midpoint"]

ax2 = ax.twinx()
ax.plot(k_fracs, hit_rg_best, "o-", color=C["fd"], lw=2, ms=5, label="Rg hit (best strength)")
ax2.plot(k_fracs, rmsd_rg, "^:", color="#4ade80", lw=1.5, ms=4, alpha=0.8, label="RMSD to baseline")
ax.axvline(fd_mid_rg, color=C["mid"], lw=1.5, ls=":", label=f"Decision midpoint ({fd_mid_rg:.2f})")
ax.axhline(0, color="black", lw=0.6, alpha=0.3)
ax.set_xlabel("Window start (step fraction)", fontsize=9)
ax.set_ylabel("Rg hit fraction", fontsize=9)
ax2.set_ylabel("RMSD (Å)", fontsize=9, color="#4ade80")
ax.set_title("(b) FrameDiff\nRadius of gyration target", fontsize=9, pad=4)
ax.set_xlim(0, 1)
lines1, labs1 = ax.get_legend_handles_labels()
lines2, labs2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labs1 + labs2, fontsize=7)
ax.grid(alpha=0.15)

# Panel C: FrameDiff helix
ax = axes[2]
hx_by_k = defaultdict(list)
for r in fd_hx_rows:
    if r["k_frac"] is not None:
        hx_by_k[round(r["k_frac"], 3)].append(r)
k_fracs_h = sorted(hx_by_k.keys())
hit_hx_best = [max((r["helix_hit"] for r in hx_by_k[k] if r["helix_hit"] is not None), default=float("nan")) for k in k_fracs_h]
fd_mid_hx = fdw["features"]["helix_proxy"]["midpoint"]

ax.plot(k_fracs_h, hit_hx_best, "o-", color=C["fd"], lw=2, ms=5, label="Helix hit (best strength)")
ax.axvline(fd_mid_hx, color=C["mid"], lw=1.5, ls=":", label=f"Decision midpoint ({fd_mid_hx:.2f})")
ax.axhline(0, color="black", lw=0.6, alpha=0.3)
ax.set_xlabel("Window start (step fraction)", fontsize=9)
ax.set_title("(c) FrameDiff\nHelix content target", fontsize=9, pad=4)
ax.set_xlim(0, 1); ax.legend(fontsize=7); ax.grid(alpha=0.15)

# Panel D: DFM GC (linear) + class-gradient mean (nonlinear)
ax = axes[3]
dfm_rows = dfm_sweep["rows"]
gc_by_k = defaultdict(list)
for r in dfm_rows:
    if r.get("k_frac") is not None:
        gc_by_k[round(r["k_frac"], 3)].append(r)
k_fracs_dfm = sorted(gc_by_k.keys())
gc_gain = [max(r.get("gc_gain", r.get("target_logp_gain", r.get("target_hit", 0))) for r in gc_by_k[k]) for k in k_fracs_dfm]

# Class-gradient mean
mean_by_k = defaultdict(list)
for r in dfm_mean.get("rows", []):
    if r.get("k_frac") is not None:
        mean_by_k[round(r["k_frac"], 3)].append(r)
k_m = sorted(mean_by_k.keys())
mean_gain = [max(r.get("target_logp_gain", 0) for r in mean_by_k[k]) for k in k_m]

samp_by_k = defaultdict(list)
for r in dfm_samp.get("rows", []):
    if r.get("k_frac") is not None:
        samp_by_k[round(r["k_frac"], 3)].append(r)
k_s = sorted(samp_by_k.keys())
samp_gain = [max(r.get("target_logp_gain", 0) for r in samp_by_k[k]) for k in k_s]

dfm_mid_gc = dfw["features"]["gc"]["midpoint"]
ax.plot(k_fracs_dfm, gc_gain, "o-", color=C["dfm"], lw=2, ms=5, label="GC content (linear)")
ax.plot(k_m, mean_gain, "s--", color="#f97316", lw=2, ms=5, label="Class log-prob/mean (nonlinear)")
ax.plot(k_s, samp_gain, "^:", color="#b91c1c", lw=2, ms=5, label="Class log-prob/sampled")
ax.axvline(dfm_mid_gc, color=C["mid"], lw=1.5, ls=":", label=f"GC midpoint ({dfm_mid_gc:.2f})")
ax.set_xlabel("Window start (step fraction)", fontsize=9)
ax.set_title("(d) Dirichlet FM\nGC (linear) vs class-grad (nonlinear)", fontsize=9, pad=4)
ax.set_xlim(0, 1); ax.legend(fontsize=7); ax.grid(alpha=0.15)

savefig(fig, "fig2_sweep_hit_vs_window.png")

# ─── Fig 3: Re-noise retention ───────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
fig.suptitle("Figure 3  ·  Re-noise retention: edits made at the decision point persist; late edits are undone",
             fontsize=11, y=1.02)

# Panel A: FrameDiff
ax = axes[0]
levels_fd = [30, 60, 85]
nat_hx = {r: fd_val["natural"][str(r)]["helix_proxy"] for r in levels_fd}
arm_defs = [
    ("helix:30:40:300", "Steps 30–40 ×300 (at decision pt)", C["fd"], "o-"),
    ("helix:0:100:30", "Full chain (steps 0–100)", "#15803d", "s--"),
    ("helix:80:90:100", "Steps 80–90 ×100 (late)", "#6b7280", "^:"),
    ("helix:90:100:10", "Last 10 steps (steps 90–100)", "#9ca3af", "D-"),
]
nat_line = [(r / 100, nat_hx[r]) for r in levels_fd]
ax.plot([x for x, _ in nat_line], [y for _, y in nat_line],
        "k--", lw=1.5, alpha=0.5, label="Natural variation")
for spec, label, col, style in arm_defs:
    row = next((r for r in fd_val["rows"] if r["arm"] == spec), None)
    if row is None: continue
    pts = [(r / 100, row["levels"][str(r)]["retention"])
           for r in levels_fd if str(r) in row["levels"]]
    ax.plot([x for x, _ in pts], [y for _, y in pts], style, color=col, lw=2, ms=6, label=label)
ax.axhline(0, color="black", lw=0.6, alpha=0.3)
ax.axhline(1, color="black", lw=0.6, ls=":", alpha=0.3)
ax.set_xlabel("Re-noised to step fraction", fontsize=9)
ax.set_ylabel("Fraction of edit retained after regeneration", fontsize=9)
ax.set_title("(a) FrameDiff, helix target", fontsize=10, pad=4)
ax.set_xlim(0.2, 0.95); ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.15)

# Panel B: Gait (force cap) - average over seeds
ax = axes[1]
levels_gait = [1, 2, 5, 10, 20, 30]
arms_to_show = {
    "k15|x64": ("Pass 15 ×64 (at decision pt)", C["gait"], "o-"),
    "10-24|x4": ("Passes 10–24 ×4", "#1d4ed8", "s--"),
    "0-49|x4": ("All passes ×4", "#60a5fa", "^:"),
    "25-49|x4": ("Passes 25–49 ×4 (late)", "#6b7280", "D:"),
    "k49|x64": ("Last pass ×64", "#9ca3af", "v-"),
}
nat_gait = defaultdict(list)
for d in gait_ret:
    for lv in levels_gait:
        nat_gait[lv].append(d["force"]["walk"]["retention"][str(lv)]["natural"])
nat_avg = {lv: np.mean(nat_gait[lv]) for lv in levels_gait}
ax.plot([lv / 50 for lv in levels_gait], [nat_avg[lv] for lv in levels_gait],
        "k--", lw=1.5, alpha=0.5, label="Natural variation")
for arm, (label, col, style) in arms_to_show.items():
    vals = []
    for lv in levels_gait:
        seed_vals = [d["force"]["walk"]["retention"][str(lv)].get(arm) for d in gait_ret]
        seed_vals = [v for v in seed_vals if v is not None]
        if seed_vals:
            vals.append((lv / 50, np.mean(seed_vals)))
    if vals:
        ax.plot([x for x, _ in vals], [y for _, y in vals], style, color=col, lw=2, ms=6, label=label)
ax.axhline(0, color="black", lw=0.6, alpha=0.3)
ax.axhline(1, color="black", lw=0.6, ls=":", alpha=0.3)
ax.set_xlabel("Re-noised to step fraction", fontsize=9)
ax.set_ylabel("Fraction of edit retained", fontsize=9)
ax.set_title("(b) Gait, force cap (walking)", fontsize=10, pad=4)
ax.set_xlim(0, 0.65); ax.legend(fontsize=7, loc="lower right"); ax.grid(alpha=0.15)

savefig(fig, "fig3_renoise_retention.png")

# ─── Fig 4: Lookahead fixes sign (FrameDiff helix) ──────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
fig.suptitle("Figure 4  ·  Lookahead gradient partially repairs the wrong-sign effect at early steps",
             fontsize=11, y=1.02)

# Panel A: hit vs lookahead depth, strength 30 and 100
ax = axes[0]
for s, col, lab in [(30.0, "#15803d", "Strength 30"), (100.0, C["fd"], "Strength 100")]:
    rows = [r for r in fd_look_hx["rows"] if abs(r["strength"] - s) < 1.0]
    rows.sort(key=lambda r: r["lookahead"])
    la = [r["lookahead"] for r in rows]
    hit = [r["hit"] for r in rows]
    ax.plot(la, hit, "o-", color=col, lw=2, ms=6, label=lab)
ax.axhline(0, color="black", lw=1, ls="--", alpha=0.5, label="No change")
ax.set_xlabel("Lookahead depth (steps)", fontsize=9)
ax.set_ylabel("Hit (steered − baseline)", fontsize=9)
ax.set_title("(a) Helix target, guided at steps 10–20\n(before the decision midpoint at step 27)", fontsize=9, pad=4)
ax.legend(fontsize=8); ax.grid(alpha=0.15)

# Panel B: same for Rg
fd_look_rg = jl(f"{R}/geometry_framediff/look_rg.json")
ax = axes[1]
for s, col, lab in [(1.0, "#15803d", "Strength 1"), (3.0, C["fd"], "Strength 3")]:
    rows = [r for r in fd_look_rg["rows"] if abs(r["strength"] - s) < 0.1]
    rows.sort(key=lambda r: r["lookahead"])
    la = [r["lookahead"] for r in rows]
    hit = [r["hit"] for r in rows]
    ax.plot(la, hit, "o-", color=col, lw=2, ms=6, label=lab)
ax.axhline(0, color="black", lw=1, ls="--", alpha=0.5, label="No change")
ax.set_xlabel("Lookahead depth (steps)", fontsize=9)
ax.set_ylabel("Hit (steered − baseline)", fontsize=9)
ax.set_title("(b) Rg target, guided at steps 10–20\n(before the decision midpoint at step 40)", fontsize=9, pad=4)
ax.legend(fontsize=8); ax.grid(alpha=0.15)
# Note: strength 3 blows up at la>5; clip y axis
ax.set_ylim(-2, 0.5)

savefig(fig, "fig4_lookahead_fix.png")

# ─── Fig 5: DFM mean vs sampled form ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
fig.suptitle("Figure 5  ·  Dirichlet FM class-gradient: mean vs sampled form for a nonlinear target",
             fontsize=11, y=1.02)

strengths = [1.0, 10.0, 100.0, 1000.0, 10000.0]
strength_colors = ["#fca5a5", "#f87171", "#ef4444", "#b91c1c", "#7f1d1d"]

for ax, (d_mean, label_m, d_samp, label_s) in [
    (axes[0], (dfm_mean, "mean", dfm_samp, "sampled")),
]:
    for data, label, style_sfx in [(d_mean, "mean form", "-"), (d_samp, "sampled form", "--")]:
        rows_by_ks = defaultdict(list)
        for r in data["rows"]:
            if r.get("k_frac") is not None:
                rows_by_ks[(round(r["k_frac"], 3), r["scale"])].append(r)
        for s, col in zip(strengths[1:4], strength_colors[1:4]):
            kf_s = sorted(k for k, sc in rows_by_ks if abs(sc - s) < 1)
            gain_s = [max(r.get("target_logp_gain", 0) for r in rows_by_ks[(k, s)]) for k in kf_s]
            lbl = f"{label} s={s:g}"
            ax.plot(kf_s, gain_s, style_sfx, color=col, lw=2, ms=5,
                    label=lbl if s == 10.0 else f"_", alpha=0.8 if s != 10.0 else 1.0)
    ax.set_xlabel("Window start (step fraction)", fontsize=9)
    ax.set_ylabel("Gain in class log-prob (nats)", fontsize=9)
    ax.set_title("(a) Class-gradient guidance, s=10\nmean (solid) vs sampled form (dashed)", fontsize=9, pad=4)
    ax.legend(fontsize=7); ax.grid(alpha=0.15); ax.set_xlim(0, 1)

# Panel B: comparison at the best window
ax = axes[1]
# For each strength, compare best window gain between mean and sampled
best_mean = {}
best_samp = {}
for r in dfm_mean["rows"]:
    k = r.get("k_frac")
    s = r.get("scale", 0)
    if k is not None:
        best_mean[s] = max(best_mean.get(s, -99), r.get("target_logp_gain", 0))
for r in dfm_samp["rows"]:
    k = r.get("k_frac")
    s = r.get("scale", 0)
    if k is not None:
        best_samp[s] = max(best_samp.get(s, -99), r.get("target_logp_gain", 0))
common_s = sorted(set(best_mean) & set(best_samp))
ax.plot(range(len(common_s)), [best_mean[s] for s in common_s], "o-", color="#f97316", lw=2, ms=7, label="Mean form")
ax.plot(range(len(common_s)), [best_samp[s] for s in common_s], "s--", color=C["dfm"], lw=2, ms=7, label="Sampled form")
ax.set_xticks(range(len(common_s)))
ax.set_xticklabels([f"{s:g}" for s in common_s], fontsize=8)
ax.set_xlabel("Guidance strength", fontsize=9)
ax.set_ylabel("Best gain (across window positions)", fontsize=9)
ax.set_title("(b) Best achievable gain at each strength\nmean vs sampled form", fontsize=9, pad=4)
ax.legend(fontsize=8); ax.grid(alpha=0.15)

savefig(fig, "fig5_dfm_mean_vs_sampled.png")

print("All figures saved.")
