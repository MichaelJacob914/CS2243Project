"""Report for stage 4 (retention) and stage 5 (onset of the force cap): means over seeds, written to REPORT45.md.

Run:  python -I motion/report45.py results/motion/wave3 [results/motion/night1209]
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np


def f2(x, n=2):
    return "" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


def main():
    d = sys.argv[1]
    out = ["# Gait model: does the model keep an edit, and where does the force cap start to work", ""]

    # ---------------------------------------------------------------- retention
    rs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "retention_s[0-9].json")))]
    if rs:
        levels = [str(l) for l in rs[0]["levels"]]
        out += ["## Stage 4: share of an edit that survives re-noising and free regeneration", "",
                f"Seeds {[r['seed'] for r in rs]}. An edit is the difference between the steered clip and the unsteered clip from the same noise. "
                "\"Natural\" is the same test on natural differences between unsteered clips.", ""]
        for task, title, unit in (("force", "Peak-force cap", "body weights"), ("speed", "Speed imposed by gradient", "heights per second")):
            groups = [("walk", "walking"), ("run", "running")] if task == "force" else [(None, "")]
            for key, lab in groups:
                blocks = [r[task][key] if key else r[task] for r in rs if task in r and (key is None or key in r[task])]
                if not blocks:
                    continue
                arms = [k for k in blocks[0]["retention"][levels[0]] if k != "natural"]
                ed = {a: np.mean([b["edits_bw" if task == "force" else "edits_heights_per_s"][a]["mean_abs_edit"] for b in blocks]) for a in arms}
                out += [f"### {title}{', ' + lab if lab else ''}", "",
                        "| Edit made at | Size of the edit (" + unit + ") | " + " | ".join(f"kept at step {l}" for l in levels) + " |",
                        "|---|---|" + "---|" * len(levels),
                        "| natural differences | | " + " | ".join(f2(np.mean([b["retention"][l]["natural"] for b in blocks])) for l in levels) + " |"]
                for a in arms:
                    out.append(f"| {a} | {f2(ed[a], 3)} | " + " | ".join(f2(np.mean([b["retention"][l][a] for b in blocks])) for l in levels) + " |")
                if task == "speed":
                    out += ["", "Share of the asked speed change reached: " + ", ".join(f"{a} {f2(np.mean([b['reached'][a] for b in blocks]))}" for a in arms) + "."]
                out.append("")

    # ---------------------------------------------------------------- onset
    os_ = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "onset_s[0-9].json")))]
    if os_:
        out += ["## Stage 5: force cap on free sampling (no anchor, no fixed channels)", "",
                f"Seeds {[r['seed'] for r in os_]}. Hit = share of the asked 15 % peak reduction, against the same noise without the cap; "
                "\"backed\" = the same share in the force the model assigns to the steered motion.", ""]
        for gname in ("standard", "fine"):
            recs = [r["grids"][gname] for r in os_ if gname in r["grids"]]
            if not recs:
                continue
            steps = recs[0]["steps"]
            dk = recs[0]["decided"]["ks"]
            dec = {n: np.mean([r["decided"][n] for r in recs], 0) for n in ("peak_vgrf_bw", "forces", "fast", "speed")}
            out += [f"### {gname.capitalize()} grid ({len(recs[0]['times']) - 1} steps)", "",
                    f"Gait samples per seed: {[r['n_gait'] for r in recs]} of {recs[0]['n']}; implied-force floor {f2(np.mean([r['implied_noise_floor_bw'] for r in recs]), 3)} body weights.", "",
                    "Fraction already fixed in the unsteered model:", "",
                    "| Step | " + " | ".join(str(k) for k in dk) + " |", "|---|" + "---|" * len(dk),
                    "| noise level | " + " | ".join(str(t) for t in recs[0]["decided"]["t"]) + " |"]
            for n, lab in (("peak_vgrf_bw", "peak force"), ("forces", "all force channels"), ("fast", "fast time band"), ("speed", "speed")):
                out.append(f"| {lab} | " + " | ".join(f2(v) for v in dec[n]) + " |")
            out.append("")
            for n_iter in (5, 1):
                for key, lab in (("hit", "hit in the force channels"), ("implied_hit", "hit backed by the motion"), ("motion_change", "change in the motion")):
                    out += [f"{n_iter} push{'es' if n_iter > 1 else ''} at one step, {lab}:", "",
                            "| Strength | " + " | ".join(str(k) for k in steps) + " | right-signed from step |", "|---|" + "---|" * (len(steps) + 1)]
                    for sc in sorted({a["scale"] for a in recs[0]["arms"]}):
                        v = [np.mean([next(a[key] for a in r["arms"] if a["n_iter"] == n_iter and a["scale"] == sc and a["step"] == k) for r in recs]) for k in steps]
                        on = next((steps[i] for i in range(len(v)) if all(x > 0.02 for x in v[i:])), None) if key != "motion_change" else ""
                        out.append(f"| x{sc:g} | " + " | ".join(f2(x) for x in v) + f" | {on if on is not None else 'never'} |")
                    out.append("")
    open(os.path.join(d, "REPORT45.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))
    print("REPORT45_OK")


if __name__ == "__main__":
    main()
