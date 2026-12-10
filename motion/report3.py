"""Report for stage 3 (motion/stage3_speed.py): the speed task scored against the same people's measured gait.

For every arm, the regenerated clips' features are compared with the measured features of the same person at the
target speed. Composite error = mean over features of |error| / (spread of that feature across people and speeds).
Arms are chosen within each family on the TUNING people and reported on the HELD-OUT people.
Two baselines use no generative model: "unchanged" (the person's base-speed gait) and "population shift" (the base
gait plus the average change of the OTHER people between the two speeds).

Run:  python -I motion/report3.py results/motion/wave2
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

SCORE = ("speed", "cadence_spm", "stride_length", "peak_vgrf_bw", "knee_rom_deg", "stance_frac", "loading_rate_bw_s", "trunk_sway_deg")
LABEL = {"speed": "speed", "cadence_spm": "cadence", "stride_length": "stride length", "peak_vgrf_bw": "peak force",
         "knee_rom_deg": "knee range", "stance_frac": "stance fraction", "loading_rate_bw_s": "loading rate", "trunk_sway_deg": "trunk sway"}


def family(name, spec):
    if name in ("paper", "frame 5-9", "no anchor"):
        return {"paper": "paper's setting", "frame 5-9": "paper's anchor at steps 5-9", "no anchor": "speed overwritten, no anchor"}[name]
    a = spec["anchor"]
    if spec["speed"] == "inpaint":
        return "speed overwritten + style anchor"
    return "speed by gradient" + ("" if a is None else f" + {a[0]} anchor")


def main():
    d = sys.argv[1]
    meas = json.load(open(os.path.join(d, "measured.json")))
    rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(d, "speed3_s[0-9].jsonl"))) for l in open(f) if l.strip()]
    seeds = sorted(set(r["seed"] for r in rows))
    people = sorted({p for v in meas.values() for p in v})
    tune, held = people[:4], people[4:]
    sd = {}
    for act in ("walk", "run"):
        for f in SCORE:
            v = [meas[k][p][f] for k in meas if k.startswith(act) for p in meas[k] if np.isfinite(meas[k][p][f])]
            sd[(act, f)] = float(np.std(v)) if len(v) > 2 else float("nan")

    def errors(pred, act, t, p):
        m = meas[f"{act}|{t}"][p]
        return {f: pred[f] - m[f] for f in SCORE}

    def composite(e, act):
        z = [abs(e[f]) / sd[(act, f)] for f in SCORE if np.isfinite(e[f]) and sd[(act, f)] > 0]
        return float(np.mean(z)) if z else float("nan")

    # per arm: list of (act, base, target, person, seed, errors dict, extras)
    table = {}
    specs = {}
    pairs_seen = set()
    for r in rows:
        specs[r["arm"]] = r["spec"]
        for pair, recs in r["people"].items():
            act, bt = pair.split(":")
            b, t = bt.split("->")
            pairs_seen.add((act, b, t))
            for p, g in recs.items():
                table.setdefault(r["arm"], []).append((act, b, t, p, r["seed"], errors(g, act, t, p), g))
    # baselines (no seeds)
    for name in ("baseline: unchanged", "baseline: population shift"):
        for act, b, t in sorted(pairs_seen):
            mb, mt = meas[f"{act}|{b}"], meas[f"{act}|{t}"]
            for p in mt:
                if p not in mb:
                    continue
                pred = dict(mb[p])
                if name.endswith("shift"):
                    others = [q for q in mt if q in mb and q != p]
                    for f in SCORE:
                        pred[f] = mb[p][f] + float(np.nanmean([mt[q][f] - mb[q][f] for q in others]))
                pred["speed"] = mt[p]["speed"]
                pred["stride_length"] = pred["speed"] * 120.0 / pred["cadence_spm"]
                table.setdefault(name, []).append((act, b, t, p, -1, errors(pred, act, t, p), {"no_gait": 0, "newton": float("nan")}))
        specs[name] = {"speed": "none", "sg": None, "anchor": None}

    def score(arm, who, act=None):
        rs = [x for x in table[arm] if x[3] in who and (act is None or x[0] == act)]
        if not rs:
            return {}
        out = {"composite": float(np.nanmean([composite(x[5], x[0]) for x in rs])),
               "cadence_mae": float(np.nanmean([abs(x[5]["cadence_spm"]) for x in rs])),
               "stride_mae": float(np.nanmean([abs(x[5]["stride_length"]) for x in rs])),
               "speed_mae": float(np.nanmean([abs(x[5]["speed"]) for x in rs])),
               "no_gait": float(np.sum([x[6].get("no_gait", 0) for x in rs])) / max(len(seeds), 1),
               "newton": float(np.nanmean([x[6].get("newton", np.nan) for x in rs]))}
        up = [x[5]["cadence_spm"] for x in rs if float(x[2]) > float(x[1])]
        dn = [x[5]["cadence_spm"] for x in rs if float(x[2]) < float(x[1])]
        out["cadence_bias_faster"] = float(np.nanmean(up)) if up else float("nan")
        out["cadence_bias_slower"] = float(np.nanmean(dn)) if dn else float("nan")
        return out

    fam = {}
    for arm in table:
        fam.setdefault("baseline" if arm.startswith("baseline") else family(arm, specs[arm]), []).append(arm)
    chosen = {}
    for name, arms in fam.items():
        if name == "baseline":
            for a in arms:
                chosen[a] = a
            continue
        best = min(arms, key=lambda a: score(a, tune).get("composite", np.inf))
        chosen[name] = best

    f2 = lambda x, n=2: "" if x is None or not np.isfinite(x) else f"{x:.{n}f}"
    out = ["# Speed task against measured gait (stage 3)", "",
           f"Seeds {seeds}; {len(people)} people; arms chosen on {', '.join(tune)} and reported on {', '.join(held)}. "
           "Composite error = mean over features of |error| divided by the spread of that feature across people and speeds "
           f"(features: {', '.join(LABEL[f] for f in SCORE)}). Lower is better.", "",
           "## Held-out people", "",
           "| Method (best arm of its family on the tuning people) | Arm | Composite, walking | Composite, running | Cadence error, walking | Cadence error, running | Cadence bias when faster / slower (walking) | Speed error | No gait |",
           "|---|---|---|---|---|---|---|---|---|"]
    order = ["baseline: unchanged", "baseline: population shift", "paper's setting", "paper's anchor at steps 5-9", "speed overwritten, no anchor",
             "speed overwritten + style anchor", "speed by gradient", "speed by gradient + frame anchor", "speed by gradient + style anchor"]
    res = {}
    for name in order:
        if name not in chosen:
            continue
        a = chosen[name]
        w, r_, al = score(a, held, "walk"), score(a, held, "run"), score(a, held)
        res[name] = {"arm": a, "walk": w, "run": r_, "all": al, "tune": score(a, tune)}
        out.append(f"| {name} | {'' if a == name else a} | {f2(w.get('composite'))} | {f2(r_.get('composite'))} | {f2(w.get('cadence_mae'), 1)} | "
                   f"{f2(r_.get('cadence_mae'), 1)} | {f2(w.get('cadence_bias_faster'), 1)} / {f2(w.get('cadence_bias_slower'), 1)} | {f2(al.get('speed_mae'))} | {f2(al.get('no_gait'), 0)} |")
    # paired consistency against the paper's setting, per held-out person
    if "paper's setting" in chosen:
        out += ["", "Held-out people for whom the method has a lower composite error than the paper's setting (all pairs and seeds pooled per person):", ""]
        for name in order:
            if name not in chosen or name == "paper's setting":
                continue
            wins = 0
            for p in held:
                a_, b_ = score(chosen[name], [p]).get("composite", np.nan), score(chosen["paper's setting"], [p]).get("composite", np.nan)
                wins += bool(a_ < b_)
            out.append(f"- {name}: {wins} of {len(held)}")
    # per-feature errors of the main methods (held-out, walking)
    out += ["", "## Error per feature, held-out people, walking (mean absolute error in the feature's own units)", "",
            "| Method | " + " | ".join(LABEL[f] for f in SCORE) + " |", "|---|" + "---|" * len(SCORE)]
    for name in order:
        if name in chosen:
            rs = [x for x in table[chosen[name]] if x[3] in held and x[0] == "walk"]
            out.append(f"| {name} | " + " | ".join(f2(float(np.nanmean([abs(x[5][f]) for x in rs])), 2) for f in SCORE) + " |")
    # where the speed gradient must act (no anchor), all people
    out += ["", "## Where the speed gradient must act (no anchor, all people): walking cadence error", ""]
    for mode, label in (("both", "gradient on top of overwriting"), ("grad", "gradient instead of overwriting")):
        arms = [a for a in table if a.startswith(mode + " ") and "+" not in a]
        if not arms:
            continue
        wins_ = sorted({a.split()[1] for a in arms}, key=lambda w: (int(w.split("-")[0]), int(w.split("-")[1])))
        scs = sorted({float(a.split("x")[-1]) for a in arms})
        out += [f"Speed by {label}:", "", "| Steps | " + " | ".join(f"x{s:g}" for s in scs) + " |", "|---|" + "---|" * len(scs)]
        for w in wins_:
            out.append(f"| {w} | " + " | ".join(f2(score(f"{mode} {w} x{s:g}", people, "walk").get("cadence_mae"), 1) if f"{mode} {w} x{s:g}" in table else "" for s in scs) + " |")
        out.append("")
    json.dump({"chosen": chosen, "results": res, "tune": tune, "held": held, "seeds": seeds}, open(os.path.join(d, "report3.json"), "w"), indent=1)
    open(os.path.join(d, "REPORT3.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("REPORT3_OK")


if __name__ == "__main__":
    main()
