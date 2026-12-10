"""Morning report for the gait-model night runs: reads stage 1 (windows_s*.json) and stage 2 (speed_s*.jsonl,
force_s*.jsonl) from one folder and writes REPORT.md plus two figures there. Pure numpy + matplotlib.

Run:  python -I motion/report.py results/motion/night1209
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

SEQ = ["#b9d4f5", "#7fb1ec", "#4a8fe3", "#257de0", "#165bab", "#0d3d76"]      # one hue, light to dark (strength)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LABEL = {"speed": "speed", "cadence_spm": "cadence", "peak_vgrf_bw": "peak vertical force", "knee_rom_deg": "knee range",
         "flight_frac": "flight fraction", "double_support_frac": "double support", "stance_frac": "stance fraction",
         "loading_rate_bw_s": "loading rate", "trunk_sway_deg": "trunk sway", "whole": "whole window",
         "kinematics": "all motion channels", "forces": "all force channels", "mean": "time averages",
         "slow": "slow time band", "middle": "middle time band", "fast": "fast time band"}


def load_jsonl(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        rows += [json.loads(l) for l in open(f) if l.strip()]
    return rows


def by_arm(rows, getter):
    """{arm: (mean over seeds, n seeds, sd over seeds)} for a scalar getter(row)."""
    acc = {}
    for r in rows:
        try:
            v = getter(r)
        except (KeyError, TypeError):
            continue
        acc.setdefault(r["arm"], []).append(v)
    return {a: (float(np.nanmean(v)), len(v), float(np.nanstd(v))) for a, v in acc.items()}


def fmt(x, nd=2):
    return "" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def interp_at(hit, val, level):
    """Value of `val` where `hit` first reaches `level` along increasing strength (linear in hit); NaN if never."""
    for i in range(len(hit)):
        if np.isfinite(hit[i]) and hit[i] >= level:
            if i == 0:
                return val[0]
            w = (level - hit[i - 1]) / (hit[i] - hit[i - 1]) if hit[i] != hit[i - 1] else 1.0
            return val[i - 1] + w * (val[i] - val[i - 1])
    return float("nan")


def main():
    d = sys.argv[1]
    out = ["# Gait model night runs: report", ""]
    singles = (0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 49)
    scales = (1.0, 4.0, 16.0, 64.0)

    # ---------------------------------------------------------------- stage 1
    wfiles = sorted(glob.glob(os.path.join(d, "windows_s*.json")))
    cad_mid = None
    if wfiles:
        w = json.load(open(wfiles[0]))
        out += ["## Stage 1: when is each feature fixed", "",
                f"Settings: {w['settings']}. Step 0 is pure noise; there are 50 sampling steps.", "",
                "Fresh noise injected into the running chain at step k. Step by which half of the feature is fixed "
                "(95% interval over chains), for the model and for the Gaussian baseline:", "",
                "| Feature | Model | Gaussian baseline | Still open at step 1 (model) | Still open at step 1 (baseline) |", "|---|---|---|---|---|"]
        ks = w["ks"]
        i1 = ks.index(1) if 1 in ks else None
        for n in w["plan"]["model"]:
            pm, pg = w["plan"]["model"][n], w["plan"]["gauss"][n]
            out.append(f"| {LABEL.get(n, n)} | {fmt(pm['midpoint'], 1)} [{fmt(pm['midpoint_ci'][0], 1)}, {fmt(pm['midpoint_ci'][1], 1)}] | "
                       f"{fmt(pg['midpoint'], 1)} [{fmt(pg['midpoint_ci'][0], 1)}, {fmt(pg['midpoint_ci'][1], 1)}] | "
                       f"{fmt(pm['open'][i1]) if i1 is not None else ''} | {fmt(pg['open'][i1]) if i1 is not None else ''} |")
        cad_mid = w["plan"]["model"]["cadence_spm"]["midpoint"]
        if "noise_subspace" in w:
            ns = w["noise_subspace"]
            out += ["", "Which part of the starting noise decides each feature: open fraction when only the top-K principal "
                    "directions of the starting noise are resampled (the rest kept).", "",
                    "| Feature | " + " | ".join(f"K={k}" for k in ns["Ks"]) + " |", "|---|" + "---|" * len(ns["Ks"])]
            for n in ("speed", "cadence_spm", "peak_vgrf_bw", "knee_rom_deg", "trunk_sway_deg", "loading_rate_bw_s", "mean", "slow", "middle", "fast"):
                if n in ns["inside"]:
                    out.append(f"| {LABEL.get(n, n)} | " + " | ".join(fmt(v) for v in ns["inside"][n]) + " |")
        fr = w.get("forward_reverse", {})
        if fr:
            lv = w["levels"]
            out += ["", "Finished samples re-noised to a step and regenerated: fraction kept (resolved fraction), real clips, model:", "",
                    "| Feature | " + " | ".join("top" if s < 0 else str(s) for s in lv) + " |", "|---|" + "---|" * len(lv)]
            for n in ("speed", "cadence_spm", "peak_vgrf_bw", "knee_rom_deg", "trunk_sway_deg", "mean", "slow", "middle", "fast"):
                if n in fr["model"]:
                    out.append(f"| {LABEL.get(n, n)} | " + " | ".join(fmt(v) for v in fr["model"][n]["R"]) + " |")
        sc = w.get("speed_cadence")
        if sc:
            out += ["", f"Cadence against speed, straight-line fit (slope in steps per minute per height per second, intercept, r): "
                    f"model samples {[round(v, 2) for v in sc['model_fit_slope_intercept_r']]}, measured clips "
                    f"{[round(v, 2) for v in sc['data_fit_slope_intercept_r']]}; {sc['model_periodic_frac']:.2f} of model samples show a periodic gait."]
        out.append("")

    # ---------------------------------------------------------------- stage 2, speed
    sp = load_jsonl(os.path.join(d, "speed_s*.jsonl"))
    fig_rows = {}
    if sp:
        seeds = sorted(set(r["seed"] for r in sp))
        g = lambda key: by_arm(sp, lambda r: r["summary"][key])
        wc, rc, dr, nw, ng = g("walk_cadence_spm_mae"), g("run_cadence_spm_mae"), g("walk_drift"), g("walk_newton"), g("no_gait")
        lw, lr = g("walk_locked_cadence_mae"), g("run_locked_cadence_mae")
        ref_w, ref_r = np.mean([v[0] for v in lw.values()]), np.mean([v[0] for v in lr.values()])
        nsteps = {r["arm"]: len(r["steps"]) for r in sp}
        out += ["## Stage 2, speed task: where the anchor acts", "",
                f"Seeds {seeds}; {sp[0]['n']} clips per run. Error = mean absolute difference from the same people's measured cadence "
                f"(steps per minute). Leaving the cadence as in the base clip gives {ref_w:.1f} (walking) and {ref_r:.1f} (running). "
                "The paper's setting is the block 0-49 at strength 1.", "",
                "| Anchor acts at | Strength | Walking error | Running error | Change from base | Force-motion mismatch | No gait | Guided steps | Seeds |",
                "|---|---|---|---|---|---|---|---|---|"]
        blocks = [a for a in wc if not a.startswith("k")]
        for a in sorted(blocks, key=lambda a: (a.split("|")[0] != "none", a.split("|")[0], float(a.split("|x")[1]))):
            win, s = a.split("|x")
            out.append(f"| {win} | {s} | {fmt(wc[a][0], 1)} | {fmt(rc[a][0], 1)} | {fmt(dr[a][0])} | {fmt(nw[a][0])} | {fmt(ng[a][0], 0)} | {nsteps[a]} | {wc[a][1]} |")
        out += ["", "One step alone. Walking cadence error by step (rows) and strength (columns):", "",
                "| Step | " + " | ".join(f"x{s:g}" for s in scales) + " | Best | Change from base at best |", "|---|" + "---|" * (len(scales) + 2)]
        best_by_k = {}
        for k in singles:
            vals = [wc.get(f"k{k}|x{s:g}", (np.nan,))[0] for s in scales]
            if not np.isfinite(vals).any():
                continue
            j = int(np.nanargmin(vals))
            best_by_k[k] = vals[j]
            out.append(f"| {k} | " + " | ".join(fmt(v, 1) for v in vals) + f" | x{scales[j]:g} | {fmt(dr.get(f'k{k}|x{scales[j]:g}', (np.nan,))[0])} |")
        out += ["", "Same for running:", "", "| Step | " + " | ".join(f"x{s:g}" for s in scales) + " |", "|---|" + "---|" * len(scales)]
        for k in singles:
            vals = [rc.get(f"k{k}|x{s:g}", (np.nan,))[0] for s in scales]
            if np.isfinite(vals).any():
                out.append(f"| {k} | " + " | ".join(fmt(v, 1) for v in vals) + " |")
        if best_by_k:
            kbest = min(best_by_k, key=best_by_k.get)
            out += ["", f"Measured best single step for walking cadence: step {kbest} (error {best_by_k[kbest]:.1f}); "
                    f"paper's setting {fmt(wc.get('0-49|x1', (np.nan,))[0], 1)}; no anchor {fmt(wc.get('none|x0', (np.nan,))[0], 1)}."]
            if cad_mid is not None and np.isfinite(cad_mid):
                out.append(f"Stage 1 puts the cadence midpoint at step {cad_mid:.1f}; the team's rule (floor of the midpoint, minus one) predicts step {max(int(np.floor(cad_mid)) - 1, 0)}.")
        out.append("")
        fig_rows["speed"] = {s: [wc.get(f"k{k}|x{s:g}", (np.nan,))[0] for k in singles] for s in scales}
        fig_rows["speed_drift"] = {s: [dr.get(f"k{k}|x{s:g}", (np.nan,))[0] for k in singles] for s in scales}
        fig_rows["speed_refs"] = {"paper": wc.get("0-49|x1", (np.nan,))[0], "none": wc.get("none|x0", (np.nan,))[0], "locked": ref_w}

    # ---------------------------------------------------------------- stage 2, force
    fo = load_jsonl(os.path.join(d, "force_s*.jsonl"))
    if fo:
        seeds = sorted(set(r["seed"] for r in fo))
        out += ["## Stage 2, force task: where the force cap acts", "",
                f"Seeds {seeds}; {fo[0]['n']} clips per run. The cap asks for a 15% lower peak vertical force at unchanged speed. "
                "Target reached = share of the asked reduction obtained (1 = all of it), against the same run without the cap. "
                "Mean vertical force must stay near 1 body weight for a steady gait.", ""]
        for act in ("walk", "run"):
            g = lambda key: by_arm(fo, lambda r: r["summary"][act][key])
            hit, mo, cad, mv, nt = g("target_hit"), g("motion_change"), g("cadence_change"), g("mean_vertical_bw"), g("newton")
            if not hit:
                continue
            ref_mv, ref_nt = mv.get("none|x0", (np.nan,))[0], nt.get("none|x0", (np.nan,))[0]
            out += [f"### {'Walking' if act == 'walk' else 'Running'}", "",
                    f"Without the cap: mean vertical force {fmt(ref_mv, 3)} body weights, force-motion mismatch {fmt(ref_nt)} m/s^2.", "",
                    "Blocks of steps:", "", "| Cap acts at | Strength | Target reached | Motion change | Cadence change | Mean vertical force | Force-motion mismatch |",
                    "|---|---|---|---|---|---|---|"]
            for a in sorted([a for a in hit if not a.startswith("k") and not a.startswith("none")], key=lambda a: (a.split("|")[0], float(a.split("|x")[1]))):
                win, s = a.split("|x")
                out.append(f"| {win} | {s} | {fmt(hit[a][0])} | {fmt(mo[a][0])} | {fmt(cad[a][0], 1)} | {fmt(mv[a][0], 3)} | {fmt(nt[a][0])} |")
            out += ["", "One step alone: target reached by step (rows) and strength (columns), then the side effects at the "
                    "strength where half of the asked reduction is reached (interpolated):", "",
                    "| Step | " + " | ".join(f"x{s:g}" for s in scales) + " | Motion change at half | Mean vertical force at half | Force-motion mismatch at half |",
                    "|---|" + "---|" * (len(scales) + 3)]
            fig_rows[f"force_{act}"] = {s: [] for s in scales}
            fig_rows[f"force_{act}_half"] = {"motion": [], "meanF": [], "newton": []}
            for k in singles:
                h = [hit.get(f"k{k}|x{s:g}", (np.nan,))[0] for s in scales]
                m_ = [mo.get(f"k{k}|x{s:g}", (np.nan,))[0] for s in scales]
                v_ = [mv.get(f"k{k}|x{s:g}", (np.nan,))[0] for s in scales]
                n_ = [nt.get(f"k{k}|x{s:g}", (np.nan,))[0] for s in scales]
                for s, hv in zip(scales, h):
                    fig_rows[f"force_{act}"][s].append(hv)
                half = [interp_at(h, x, 0.5) for x in (m_, v_, n_)]
                for key, hv in zip(("motion", "meanF", "newton"), half):
                    fig_rows[f"force_{act}_half"][key].append(hv)
                if np.isfinite(h).any():
                    out.append(f"| {k} | " + " | ".join(fmt(v) for v in h) + f" | {fmt(half[0])} | {fmt(half[1], 3)} | {fmt(half[2])} |")
            out.append("")

    # ---------------------------------------------------------------- figure
    if fig_rows:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK2,
                             "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                             "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 9.5,
                             "axes.titleweight": "bold", "axes.titlelocation": "left"})
        panels = [k for k in ("speed", "speed_drift", "force_walk", "force_run") if k in fig_rows]
        fig, ax = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.9), dpi=110, squeeze=False)
        titles = {"speed": ("Speed task: walking cadence error", "error (steps per minute)"),
                  "speed_drift": ("Speed task: change from the base clip", "mean change (normalised units)"),
                  "force_walk": ("Force cap, walking: target reached", "share of the asked reduction"),
                  "force_run": ("Force cap, running: target reached", "share of the asked reduction")}
        for a, key in zip(ax[0], panels):
            for s, c in zip(scales, SEQ[1:5]):
                a.plot(singles, fig_rows[key][s], color=c, lw=2, marker="o", ms=4, mec="white", mew=0.8, label=f"strength x{s:g}")
            if key == "speed":
                for name, ls in (("paper", "-"), ("locked", (0, (4, 3))), ("none", (0, (1, 2)))):
                    a.axhline(fig_rows["speed_refs"][name], color=INK, lw=1.0, ls=ls)
                    a.text(49, fig_rows["speed_refs"][name], {"paper": "paper's setting", "locked": "cadence unchanged", "none": "no anchor"}[name],
                           ha="right", va="bottom", fontsize=7.5, color=INK2)
            if key.startswith("force"):
                a.axhline(1.0, color=INK, lw=1.0)
            a.set(title=titles[key][0], xlabel="the one sampling step where the term acts", ylabel=titles[key][1])
        ax[0][0].legend(frameon=False, fontsize=8, title="one hue: darker = stronger", title_fontsize=7.5)
        fig.tight_layout()
        fig.savefig(os.path.join(d, "sweep.png"))
        plt.close(fig)
        out += ["Figure: `sweep.png` (single-step arms; strength by shade).", ""]
    open(os.path.join(d, "REPORT.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out[:60]))
    print("REPORT_OK", os.path.join(d, "REPORT.md"))


if __name__ == "__main__":
    main()
