"""Convert the gait session's result files (motion/stage1_windows.py, motion/stage2_sweep.py) to the shared
windows.json / sweep.json layout of xdomain/common.py, so GaitDynamics enters the cross-domain summary.
Read-only on the gait outputs; nothing in motion/ is imported or changed.

Stage 1 mapping
  features        finished samples of the model re-noised to a step (their forward_reverse / model_own / O; null =
                  forward_reverse / gauss / O). Their level -1 (top noise level, signal kept) is plotted at step 0.
  features_chain  fresh noise replacing the running chain's implied noise at step k (their plan / model / open; null =
                  plan / gauss / open).
  Seeds are averaged.
Stage 2 mapping (one goal per task, activity and arm family)
  arm "none|x0" -> none; "0-49|x<s>" -> all; "k<step>|x<s>" -> a window of one step; a block "a-b|x<s>" of five steps
  -> a window of width 0.1. Other blocks are kept in the json under "other_arms" and not used for the comparison.
  Seeds are combined with weights n; the standard error is taken across seeds.

Run:  python -I xdomain/convert_motion.py --src results/motion/night1209 --out results/motion
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from xdomain import common as C

T = 50
SCALE = {"speed": "coarse", "flight_frac": "coarse", "cadence_spm": "mid", "stance_frac": "mid",
         "double_support_frac": "mid", "peak_vgrf_bw": "mid", "trunk_sway_deg": "mid", "knee_rom_deg": "mid",
         "loading_rate_bw_s": "fine", "fast": "fine", "middle": "mid", "slow": "coarse", "mean": "coarse",
         "whole": "all", "kinematics": "all", "forces": "all"}
LABEL = {"speed": "speed", "cadence_spm": "cadence", "peak_vgrf_bw": "peak vertical force", "trunk_sway_deg": "trunk sway",
         "loading_rate_bw_s": "loading rate", "knee_rom_deg": "knee range", "flight_frac": "flight fraction",
         "stance_frac": "stance fraction", "double_support_frac": "double support", "whole": "whole window",
         "kinematics": "all motion channels", "forces": "all force channels", "mean": "time averages",
         "slow": "slow time band", "middle": "middle time band", "fast": "fast time band"}
ORDER = ["speed", "cadence_spm", "peak_vgrf_bw", "trunk_sway_deg", "loading_rate_bw_s"]      # first five are plotted


def _mean(arrs):
    a = np.array([[np.nan if v is None else v for v in r] for r in arrs], dtype=np.float64)
    with np.errstate(all="ignore"):
        return np.nanmean(a, axis=0)


def windows(src: str) -> dict | None:
    files = sorted(f for f in glob.glob(os.path.join(src, "windows*.json")) if "partial" not in f)
    if not files:
        return None
    ws = [json.load(open(f)) for f in files]
    ks, levels = ws[0]["ks"], ws[0]["levels"]
    ws = [w for w in ws if w["ks"] == ks and w["levels"] == levels]
    k_frac = [k / T for k in ks]
    l_frac = [max(l, 0) / T for l in levels]
    names = [n for n in ORDER if n in ws[0]["plan"]["model"]] + [n for n in ws[0]["plan"]["model"] if n not in ORDER]
    feats, chain = {}, {}
    for n in names:
        fr = [w["forward_reverse"] for w in ws]
        if all(n in f.get("model_own", {}) for f in fr):
            feats[n] = C.window_feature(l_frac, _mean([f["model_own"][n]["O"] for f in fr]),
                                        open_null=_mean([f["gauss"][n]["O"] for f in fr]) if all(n in f.get("gauss", {}) for f in fr) else None,
                                        scale=SCALE.get(n, ""), label=LABEL.get(n, n),
                                        fresh_var=float(np.mean([w["total_var"]["model"][n] for w in ws])))
        chain[n] = C.window_feature(k_frac, _mean([w["plan"]["model"][n]["open"] for w in ws]),
                                    open_null=_mean([w["plan"]["gauss"][n]["open"] for w in ws]),
                                    scale=SCALE.get(n, ""), label=LABEL.get(n, n))
    p = C.windows_payload("GaitDynamics", "stanfordnmbl/GaitDynamics diffusion (public weights)", T, l_frac, feats,
                          {"source": [os.path.basename(f) for f in files], "levels": levels, "ks": ks,
                           "settings": ws[0].get("settings"), "converted_by": "xdomain/convert_motion.py",
                           "note": "features: finished model samples re-noised to a step (level -1 = top noise level, "
                                   "plotted at 0); features_chain: fresh noise at step k of a running chain"})
    p["features_chain"], p["chain_step_frac"] = chain, k_frac
    return p


def _arm(window: str):
    """-> (arm, k_frac, width_frac, family) or None for blocks that are not part of the comparison."""
    if window == "none":
        return "none", None, 0.0, None
    if window == "0-49":
        return "all", None, 1.0, None
    m = re.fullmatch(r"k(\d+)", window)
    if m:
        return "window", int(m.group(1)) / T, 1.0 / T, "single step"
    m = re.fullmatch(r"(\d+)-(\d+)", window)
    if m and int(m.group(2)) - int(m.group(1)) == 4:
        return "window", int(m.group(1)) / T, 0.1, "five-step block"
    return None


def _rows(lines, goal, arm, k_frac, width, scale, metrics):
    """Combine the per-seed summaries of one arm. metrics: name -> function(line) -> (value, n)."""
    row = {"goal": goal, "arm": arm, "k_frac": k_frac, "width_frac": width, "scale": scale, "seeds": len(lines)}
    for name, get in metrics.items():
        vals = [get(l) for l in lines]
        vals = [(v, n) for v, n in vals if v is not None and isinstance(v, (int, float)) and math.isfinite(v) and n]
        if vals:
            v, n = np.array([a for a, _ in vals], dtype=np.float64), np.array([b for _, b in vals], dtype=np.float64)
            row[name] = float((v * n).sum() / n.sum())
            row[name + "_sem"] = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else float("nan")
            row[name + "_n"] = int(n.sum())
        else:
            row[name] = float("nan")
    return row


def sweep(src: str) -> dict | None:
    by_task = {}
    for f in sorted(glob.glob(os.path.join(src, "speed_s*.jsonl")) + glob.glob(os.path.join(src, "force_s*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if line:
                d = json.loads(line.replace("NaN", "null"))
                by_task.setdefault(d["task"], {}).setdefault(d["arm"], []).append(d)
    if not by_task:
        return None
    goals, rows, other = {}, [], []
    for task, arms in by_task.items():
        for act in ("walk", "run"):
            if task == "speed":
                metrics = {m: (lambda l, m=m: (l["summary"].get(f"{act}_{m}"), l.get("n", 1)))
                           for m in ("cadence_spm_mae", "stride_length_mae", "peak_vgrf_bw_mae", "drift", "newton")}
                meta = {"target": "cadence_spm_mae", "target_label": "cadence error vs measured (steps/min)",
                        "higher_is_better": False, "drift": ["drift", "stride_length_mae"], "validity": ["newton"],
                        "feature": "cadence_spm", "scale": "mid",
                        "note": "steering term = the paper's anchor to the base clip; target = error against the "
                                "same people's measured clips at the target speed"}
            else:
                metrics = {m: (lambda l, m=m: ((l["summary"].get(act) or {}).get(m), (l["summary"].get(act) or {}).get("n", 0)))
                           for m in ("target_hit", "motion_change", "cadence_change", "newton", "mean_vertical_bw", "peak_bw")}
                meta = {"target": "target_hit", "target_label": "share of the asked force reduction reached",
                        "higher_is_better": True, "drift": ["motion_change", "cadence_change"],
                        "validity": ["newton", "mean_vertical_bw"], "feature": "peak_vgrf_bw", "scale": "mid",
                        "note": "steering term = cap on the peak vertical force at 85 % of the clip's own peak"}
            for family in ("single step", "five-step block"):
                goal = f"{task}, {act}ning, {family}".replace("walkning", "walking").replace("running", "running")
                grows = []
                for arm_name, lines in arms.items():
                    a = _arm(lines[0]["window"])
                    if a is None:
                        continue
                    arm, kf, width, fam = a
                    if fam is not None and fam != family:
                        continue
                    grows.append(_rows(lines, goal, arm, kf, width, float(lines[0]["scale"]), metrics))
                if any(r["arm"] == "window" and math.isfinite(r[meta["target"]]) for r in grows):
                    goals[goal] = dict(meta)
                    rows += grows
        other += [{"task": task, "arm": n, "window": ls[0]["window"], "scale": ls[0]["scale"],
                   "summary": [l["summary"] for l in ls]} for n, ls in arms.items() if _arm(ls[0]["window"]) is None]
    p = C.sweep_payload("GaitDynamics", "stanfordnmbl/GaitDynamics diffusion (public weights)", T, goals, rows,
                        {"converted_by": "xdomain/convert_motion.py", "source": src})
    p["other_arms"] = other
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results/motion/night1209")
    ap.add_argument("--out", default="results/motion")
    a = ap.parse_args()
    w, s = windows(a.src), sweep(a.src)
    if w is not None:
        C.save_json(os.path.join(a.out, "windows.json"), w)
        C.plot_windows(w, os.path.join(a.out, "windows.png"))
        wc = dict(w, features=w["features_chain"], step_frac=w["chain_step_frac"])
        C.plot_windows(wc, os.path.join(a.out, "windows_chain.png"))
        print("stage 1:", {n: (round(f["midpoint"], 3) if math.isfinite(f["midpoint"]) else None) for n, f in w["features_chain"].items()})
    if s is not None:
        C.save_json(os.path.join(a.out, "sweep.json"), s)
        C.plot_sweep(s, os.path.join(a.out, "sweep.png"))
        print("stage 2 goals:", list(s["goals"]), "rows:", len(s["rows"]))
    if w is None and s is None:
        print("no gait result files in", a.src)


if __name__ == "__main__":
    main()
