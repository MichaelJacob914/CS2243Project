"""Print the data rows behind each chart of the paper-plan doc, read from the result files.

Run: venvs/geom/bin/python -I xdomain/doc_chart_rows.py
"""
from __future__ import annotations

import json
import os
from collections import defaultdict

import numpy as np

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def jl(path):
    return json.load(open(os.path.join(R, path)))


def js(rows):
    """Rows as a compact JS array literal."""
    out = []
    for r in rows:
        parts = []
        for k, v in r.items():
            if v is None:
                parts.append(f"{k}:null")
            elif isinstance(v, str):
                parts.append(f"{k}:'{v}'")
            else:
                parts.append(f"{k}:{v:g}")
        out.append("{" + ", ".join(parts) + "}")
    return "[" + ",".join(out) + "]"


def show(name, rows, source):
    print(f"\n## {name}  ({len(rows)} rows; {source})")
    print(js(rows))


def r2(x):
    return None if x is None else round(float(x), 2)


# 1. decision midpoints, as a fraction of the chain
rows = []
gait = [("speed", 0.6, 3.0), ("peak ground force", 0.7, 8.1), ("trunk sway", 0.9, 7.9),
        ("cadence", 1.2, 11.6), ("knee range", 1.3, 6.7), ("fast time band", 4.2, 25.5)]
for feat, mid, base in gait:  # steps of 50, from results/motion/night1209/REPORT.md (seed 0)
    rows.append({"model": "Gait", "feature": feat, "mid": round(mid / 50, 3), "base": round(base / 50, 3)})
fw = jl("geometry_framediff/windows.json")["features"]
for key, feat in [("helix_proxy", "helix content"), ("rg", "radius of gyration"),
                  ("ca_mae", "CA spacing error"), ("clash_rate", "clash rate")]:
    rows.append({"model": "Protein", "feature": feat, "mid": r2(fw[key]["midpoint"]),
                 "base": r2(fw[key].get("midpoint_null"))})
dw = jl("sequence_dirichlet_fm/windows.json")["features"]
for key, feat in [("gc", "GC content"), ("sequence", "all positions"),
                  ("class_logp", "class log-probability"), ("motif", "6-base motif")]:
    rows.append({"model": "DNA", "feature": feat, "mid": r2(dw[key]["midpoint"]),
                 "base": r2(dw[key].get("midpoint_null"))})
show("midpoints", rows, "night1209/REPORT.md, geometry_framediff/windows.json, sequence_dirichlet_fm/windows.json")

# 2. FrameDiff: hit by window start at one strength per goal
rows = []
for goal, fname, key, strength in [("Helix content", "sweep_helix", "helix_hit", 30.0),
                                   ("Radius of gyration", "sweep_rg", "rg_hit", 1.0)]:
    d = jl(f"geometry_framediff/{fname}.json")
    for r in sorted((r for r in d["rows"] if r["scale"] == strength and r["k_frac"] is not None),
                    key=lambda r: r["k_frac"]):
        rows.append({"goal": goal, "start": round(r["k_frac"] * 100), "hit": r2(r[key])})
    allrow = next(r for r in d["rows"] if r["scale"] == strength and r["k_frac"] is None)
    print(f"   {goal} x{strength:g}: every step hit {r2(allrow[key])}, rmsd {r2(allrow['rmsd'])}")
show("framediff_sweep", rows, "geometry_framediff/sweep_helix.json (strength 30), sweep_rg.json (strength 1)")

# 3. FrameDiff: lookahead
rows = []
for r in jl("geometry_framediff/look_helix.json")["rows"]:
    rows.append({"strength": f"strength {r['strength']:g}", "depth": r["lookahead"], "hit": r2(r["hit"])})
show("framediff_lookahead", rows, "geometry_framediff/look_helix.json")

# 4. FrameDiff: share of a helix edit kept, by the window where it was made
arms = {}
for fname in ("validity", "profile"):
    for r in jl(f"geometry_framediff/{fname}.json")["rows"]:
        arms[r["arm"]] = r
rows = []
for arm in ["helix:30:40:100", "helix:40:50:100", "helix:50:60:100", "helix:60:70:100",
            "helix:70:80:100", "helix:80:90:100", "helix:90:100:10"]:
    r = arms[arm]
    _, a, b, s = arm.split(":")
    rows.append({"made": f"{a}-{b}", "strength": float(s), "hit": r2(r["hit"]),
                 "kept60": r2(r["levels"]["60"]["retention"]), "kept85": r2(r["levels"]["85"]["retention"])})
nat = jl("geometry_framediff/validity.json")["natural"]
print("   natural helix retention:", {k: r2(v["helix_proxy"]) for k, v in nat.items()})
show("framediff_retention", rows, "geometry_framediff/validity.json, profile.json")

# 5. gait: force cap on free sampling, by step (5 pushes, strength 16, 3 seeds)
by = defaultdict(list)
for s in range(3):
    for a in jl(f"motion/wave3/onset_s{s}.json")["grids"]["standard"]["arms"]:
        if a["n_iter"] == 5 and a["scale"] == 16.0:
            by[a["step"]].append(a)
rows = [{"step": k, "reached": r2(np.mean([a["hit"] for a in by[k]])),
         "backed": r2(np.mean([a["implied_hit"] for a in by[k]])),
         "motion": r2(np.mean([a["motion_change"] for a in by[k]]))} for k in sorted(by)]
show("gait_force_free", rows, "motion/wave3/onset_s0..2.json")

# 6. gait: share of a force-cap edit kept after re-noising to step 10 and 30 (walking, 3 seeds)
rt = [jl(f"motion/wave3/retention_s{s}.json") for s in range(3)]
names = {"k15|x64": "step 15", "10-24|x4": "steps 10-24", "k20|x64": "step 20", "0-49|x4": "every step",
         "25-49|x4": "steps 25-49", "k40|x64": "step 40", "k49|x64": "last step"}
rows = []
for arm, label in names.items():
    row = {"made": label}
    for lv in ("10", "30"):
        row[f"kept{lv}"] = r2(np.mean([d["force"]["walk"]["retention"][lv][arm] for d in rt]))
    rows.append(row)
print("   natural:", {lv: r2(np.mean([d["force"]["walk"]["retention"][lv]["natural"] for d in rt])) for lv in ("10", "30")})
show("gait_force_retention", rows, "motion/wave3/retention_s0..2.json")
sp = {}
for arm in rt[0]["speed"]["retention"]["1"]:
    sp[arm] = {lv: r2(np.mean([d["speed"]["retention"][lv][arm] for d in rt])) for lv in ("1", "10", "30")}
print("   speed-edit retention (re-noised to step 1 / 10 / 30):", sp)

# 7. gait speed task: walking cadence error of one guided step (best strength), night runs
steps = [0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 49]
best = [24.3, 21.4, 20.4, 18.8, 18.0, 18.9, 19.1, 19.8, 19.8, 19.7, 20.3, 21.8, 24.0, 27.2, 28.3]
show("gait_speed_single_step", [{"step": k, "err": e} for k, e in zip(steps, best)], "motion/night1209/REPORT.md")

# 8. gait speed task on held-out people: composite error, walking / running
rep = [("population shift, no model", 0.24, 0.26), ("anchor at steps 5-9", 0.63, 0.56),
       ("paper setting, every step", 0.77, 0.64), ("base gait unchanged", 0.81, 0.54),
       ("speed gradient + frame anchor", 0.81, 0.79), ("speed gradient", 1.09, 1.22),
       ("speed gradient + style anchor", 1.11, 1.11), ("overwritten speed + style anchor", 1.17, 1.50),
       ("overwritten speed, no anchor", 1.84, 2.54)]
show("gait_speed_heldout", [{"method": m, "walk": w, "run": r} for m, w, r in rep], "motion/wave2/REPORT3.md")

# 9. Dirichlet FM: GC hit by window (flat variant, strength 1) and class gradient (strength 1000)
d = jl("sequence_dirichlet_fm/sweep.json")
rows = [{"start": round(r["k_frac"] * 100), "hit": r2(r["gc_gain"])}
        for r in sorted((r for r in d["rows"] if r["goal"] == "gc_plus_0.10_flat" and r["scale"] == 1.0
                         and r["k_frac"] is not None), key=lambda r: r["k_frac"])]
show("dfm_gc", rows, "sequence_dirichlet_fm/sweep.json (flat variant, strength 1)")
rows = []
for form in ("mean", "sampled"):
    d = jl(f"sequence_dirichlet_fm/sweep_classgrad_{form}.json")
    for r in sorted((r for r in d["rows"] if r["scale"] == 1000.0 and r["k_frac"] is not None),
                    key=lambda r: r["k_frac"]):
        rows.append({"form": form, "start": round(r["k_frac"] * 100), "gain": r2(r["target_logp_gain"])})
    allrow = next(r for r in d["rows"] if r["scale"] == 1000.0 and r["k_frac"] is None)
    print(f"   {form} x1000 every step: {r2(allrow['target_logp_gain'])}, hamming {r2(allrow['hamming'])}")
show("dfm_classgrad", rows, "sequence_dirichlet_fm/sweep_classgrad_{mean,sampled}.json (strength 1000)")
d = jl("sequence_dirichlet_fm/sweep.json")
cfg = [(r["k_frac"], r["scale"], r2(r["target_logp_gain"])) for r in d["rows"] if r["goal"] == "class_cfg"]
print("   class CFG (k, g, logp gain):", [c for c in cfg if c[1] in (3.0, 27.0)])

# 10. robots: Tool Hang final success per seed
runs = jl("chain/s3_toolhang/summary.json")["runs"]
rows = [{"arm": v["arm"], "seed": v["seed"], "final": r2(v["final_det"]), "best": r2(v["best_det"])}
        for v in sorted(runs.values(), key=lambda v: (v["arm"], v["seed"]))]
show("toolhang_final", rows, "chain/s3_toolhang/summary.json")
