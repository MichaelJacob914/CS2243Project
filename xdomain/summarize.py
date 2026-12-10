"""Cross-domain summary of the "when to steer" runs: one table and one figure from the per-domain result files.

Reads results/<domain>/windows.json and results/<domain>/sweep.json (format: xdomain/common.py) for every domain
directory given, and writes results/xdomain/summary.json, summary.md and summary.png.

Per goal it reports
  * the stage 1 prediction: decision midpoint of the feature the goal steers, the same for the structure-free null,
    and the step the team's frozen rule picks (k* = floor(midpoint in steps) - 1, exp15);
  * the stage 2 measurement, strength-matched: for a fixed level of target hit, the collateral drift of every window
    start (interpolated along the strength sweep), the window with the lowest drift, the drift of the window at
    step 0, and the drift of steering at every step (each field's default);
  * timing gain = drift at step 0 / drift at the best window, at the same target hit (1 = timing does not matter).

Run:  python -I xdomain/summarize.py --results results --domains motion geometry_framediff sequence_dirichlet_fm
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from xdomain import common as C


def _num(v):
    return float("nan") if v is None else float(v)


def _levels(rows, goal, g):
    """Target-hit levels for the matched comparison: the goal's own `match_levels`, else 50 % and 80 % of the way
    from the unsteered value to the best value the every-step arm reaches."""
    if g.get("match_levels"):
        return [float(v) for v in g["match_levels"]]
    t = g["target"]
    none = [_num(r.get(t)) for r in rows if r["goal"] == goal and r["arm"] == "none"]
    alls = [_num(r.get(t)) for r in rows if r["goal"] == goal and r["arm"] == "all"]
    alls = [a for a in alls if math.isfinite(a)]
    if not none or not alls or not math.isfinite(none[0]):
        return []
    best = max(alls) if g.get("higher_is_better", True) else min(alls)
    return [none[0] + f * (best - none[0]) for f in (0.5, 0.8)]


def goal_summary(sweep: dict, windows: dict | None, goal: str) -> dict:
    g, rows, T = sweep["goals"][goal], sweep["rows"], sweep["n_steps"]
    out = {"domain": sweep["domain"], "goal": goal, "scale": g.get("scale", ""), "feature": g.get("feature"),
           "n_steps": T, "levels": []}
    f = (windows or {}).get("features", {}).get(g.get("feature") or "", None)
    if f is not None:
        mid = _num(f.get("midpoint"))
        out.update(midpoint=mid, midpoint_null=_num(f.get("midpoint_null")), earliness=_num(f.get("earliness")),
                   rule_k_frac=(max(math.floor(mid * T) - 1, 0) / T if math.isfinite(mid) else float("nan")))
    for level in _levels(rows, goal, g):
        entry = {"target_level": level, "metrics": {}}
        for metric in list(g.get("drift", [])) + list(g.get("validity", [])):
            fr = C.matched_frontier(rows, goal, g["target"], metric, level)
            win = {float(k): v for k, v in fr.items() if k != "all" and math.isfinite(v)}
            m = {"by_window": fr, "every_step": fr.get("all", float("nan"))}
            if win:
                kb = min(win, key=win.get)
                k0 = min(win)                                     # earliest window that reaches the level
                m.update(best_k_frac=kb, best=win[kb], first_k_frac=k0, at_first=win[k0],
                         reached_by=sorted(win), gain_vs_first=(win[k0] / win[kb] if win[kb] > 0 else float("nan")),
                         gain_vs_every_step=(m["every_step"] / win[kb] if win[kb] > 0 and math.isfinite(m["every_step"])
                                             else float("nan")))
            entry["metrics"][metric] = m
        out["levels"].append(entry)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--domains", nargs="+", default=["motion", "geometry_framediff", "sequence_dirichlet_fm"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out_dir = a.out or os.path.join(a.results, "xdomain")
    goals, feats, missing = [], [], []
    for d in a.domains:
        wp, sp = (os.path.join(a.results, d, n) for n in ("windows.json", "sweep.json"))
        w = json.load(open(wp)) if os.path.exists(wp) else None
        s = json.load(open(sp)) if os.path.exists(sp) else None
        if w is None:
            missing.append(wp)
        else:
            for name, f in w["features"].items():
                feats.append({"domain": w["domain"], "feature": name, "label": f.get("label") or name,
                              "scale": f.get("scale", ""), "midpoint": _num(f.get("midpoint")),
                              "midpoint_null": _num(f.get("midpoint_null")), "earliness": _num(f.get("earliness"))})
        if s is None:
            missing.append(sp)
        else:
            goals += [goal_summary(s, w, goal) for goal in s["goals"]]
    C.save_json(os.path.join(out_dir, "summary.json"), {"features": feats, "goals": goals, "missing": missing})

    fm = lambda v, p=2: "n/a" if v is None or not math.isfinite(v) else f"{v:.{p}f}"
    md = ["# When to steer: cross-domain summary", "",
          "Step fractions: 0 = pure noise, 1 = finished sample. Earliness = null midpoint - model midpoint "
          "(positive: the model fixes the feature earlier than a structure-free model with the same statistics).", "",
          "## Stage 1: when each feature is decided", "",
          "| domain | feature | scale | midpoint | null midpoint | earliness |", "|---|---|---|---|---|---|"]
    md += [f"| {f['domain']} | {f['label']} | {f['scale']} | {fm(f['midpoint'])} | {fm(f['midpoint_null'])} | "
           f"{fm(f['earliness'])} |" for f in feats]
    md += ["", "## Stage 2: collateral drift at matched target hit", "",
           "| domain | goal | steered feature midpoint | rule's step | target level | metric | best window start | "
           "value there | earliest window reaching the level | value there | every step | gain vs earliest |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in goals:
        for lv in g["levels"]:
            for metric, m in lv["metrics"].items():
                md.append(f"| {g['domain']} | {g['goal']} | {fm(g.get('midpoint'))} | {fm(g.get('rule_k_frac'))} | "
                          f"{fm(lv['target_level'], 3)} | {metric} | {fm(m.get('best_k_frac'))} | {fm(m.get('best'), 3)} | "
                          f"{fm(m.get('first_k_frac'))} | {fm(m.get('at_first'), 3)} | {fm(m.get('every_step'), 3)} | "
                          f"{fm(m.get('gain_vs_first'))} |")
    if missing:
        md += ["", "Missing files: " + ", ".join(missing)]
    with open(os.path.join(out_dir, "summary.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")

    # figure: (a) predicted step (rule) against the measured best window; (b) earliness against timing gain
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    doms = list(dict.fromkeys(g["domain"] for g in goals))
    col = {d: C.SLOTS[i] for i, d in enumerate(doms[:len(C.SLOTS)])}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2))
    pts = []
    for g in goals:
        lv = g["levels"][0] if g["levels"] else None
        m = next(iter(lv["metrics"].values())) if lv and lv["metrics"] else {}
        pts.append((g, m))
    for g, m in pts:
        c = col.get(g["domain"], C.INK2)
        if math.isfinite(_num(g.get("rule_k_frac"))) and math.isfinite(_num(m.get("best_k_frac"))):
            axs[0].scatter(g["rule_k_frac"], m["best_k_frac"], s=70, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            axs[0].annotate(g["goal"], (g["rule_k_frac"], m["best_k_frac"]), xytext=(6, 5), textcoords="offset points",
                            fontsize=8, color=C.INK)
        if math.isfinite(_num(g.get("earliness"))) and math.isfinite(_num(m.get("gain_vs_first"))):
            axs[1].scatter(g["earliness"], m["gain_vs_first"], s=70, color=c, edgecolor="white", linewidth=1.5, zorder=3)
            axs[1].annotate(g["goal"], (g["earliness"], m["gain_vs_first"]), xytext=(6, 5), textcoords="offset points",
                            fontsize=8, color=C.INK)
    axs[0].plot([0, 1], [0, 1], color=C.INK2, linewidth=0.8)
    C._axes(axs[0], "step picked by the window rule (fraction of the chain)", "best window start measured in the sweep")
    axs[0].set_title("does the unsteered measurement predict where to steer?", color=C.INK, fontsize=10, loc="left")
    axs[1].axhline(1.0, color=C.INK2, linewidth=0.8)
    C._axes(axs[1], "earliness of the steered feature (null midpoint - model midpoint)",
            "drift at the earliest window / drift at the best window")
    axs[1].set_title("does timing matter more where features are decided early?", color=C.INK, fontsize=10, loc="left")
    for d in doms:
        axs[1].scatter([], [], s=50, color=col.get(d, C.INK2), label=d)
    if doms:
        axs[1].legend(frameon=False, fontsize=8, labelcolor=C.INK)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "summary.png"), dpi=150)
    print("\n".join(md))


if __name__ == "__main__":
    main()
