"""exp34 summaries: condition share, swap curves (when the condition is decided) and branch curves (when the noise is
decided), per model and group kind. Plain text; mean +- standard error over groups / states / words.

    python scripts/exp34/summarize.py <run dir> [<run dir> ...]
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np


def ms(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return "   nan     "
    se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return f"{v.mean():6.3f}+-{se:.3f}"


def crossing(ks, ys, level=0.5):
    """First k (linear interpolation) at which the curve reaches `level`."""
    for i in range(1, len(ks)):
        if ys[i - 1] < level <= ys[i]:
            return ks[i - 1] + (level - ys[i - 1]) / (ys[i] - ys[i - 1]) * (ks[i] - ks[i - 1])
    return float("nan")


def images(rows, out):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["group"], r["kind"])].append(r)
    done = [g for g, rs in groups.items() if any(r["measure"] == "group_done" for r in rs)]
    out.append(f"{len(done)} finished groups")
    for kind in ("near", "random"):
        gs = [groups[g] for g in done if g[1] == kind]
        out.append(f"\n== {kind} groups (n={len(gs)})")
        cfgs = sorted({r["cfg"] for rs in gs for r in rs if r["measure"] == "decomp"}, key=float)
        for cfg in cfgs:
            share = [float(r["value2"]) / float(r["value"]) for rs in gs for r in rs
                     if r["measure"] == "decomp" and r["cfg"] == cfg]
            top1 = [float(r["value2"]) for rs in gs for r in rs if r["measure"] == "class_stats" and r["cfg"] == cfg]
            ent = [float(r["value3"]) for rs in gs for r in rs if r["measure"] == "class_stats" and r["cfg"] == cfg]
            out.append(f"  cfg {cfg}: condition share {ms(share)}  top-1 = own class {ms(top1)}  top-1 entropy {ms(ent)}")
        ks = sorted({int(r["k"]) for rs in gs for r in rs if r["measure"] == "swap"})
        pos = {k: [] for k in ks}
        pa = {k: [] for k in ks}
        cross = []
        for rs in gs:
            per = defaultdict(list)
            for r in rs:
                if r["measure"] == "swap":
                    per[int(r["k"])].append(r)
            curve = [np.mean([float(r["value3"]) for r in per[k]]) for k in ks]
            for k, c in zip(ks, curve):
                pos[k].append(c)
                pa[k].append(np.mean([float(r["value"]) > float(r["value2"]) for r in per[k]]))
            cross.append(crossing(ks, curve))
        out.append("  swap (class a for j < k, then b): k, feature position (1 = a), fraction p_a > p_b")
        for k in ks:
            out.append(f"    k{k:2d}  pos {ms(pos[k])}  p_a>p_b {ms(pa[k])}")
        out.append(f"    crossing of pos = .5 at k = {ms(cross)}")
        bks = sorted({int(r["k"]) for rs in gs for r in rs if r["measure"] == "branch"})
        out.append("  branch (noise resolution): k, rho = 1 - vb(k)/vb(0), top-1 agreement")
        rho_cross = []
        rho = {k: [] for k in bks}
        agr = {k: [] for k in bks}
        for rs in gs:
            vb = {int(r["k"]): float(r["value2"]) for r in rs if r["measure"] == "branch"}
            ag = {int(r["k"]): float(r["value3"]) for r in rs if r["measure"] == "branch"}
            curve = [1 - vb[k] / vb[0] for k in bks]
            for k, c in zip(bks, curve):
                rho[k].append(c)
                agr[k].append(ag[k])
            rho_cross.append(crossing(bks, curve))
        for k in bks:
            out.append(f"    k{k:2d}  rho {ms(rho[k])}  agree {ms(agr[k])}")
        out.append(f"    crossing of rho = .5 at k = {ms(rho_cross)}")


def pi05(rows, out):
    states = defaultdict(list)
    for r in rows:
        states[(r["task"], r["init"])].append(r)
    done = [s for s, rs in states.items() if any(r["measure"] == "state_done" for r in rs)]
    out.append(f"{len(done)} finished states")
    share = [float(r["value2"]) / float(r["value"]) for s in done for r in states[s] if r["measure"] == "decomp"]
    out.append(f"  prompt share of first-chunk variance (specific prompts): {ms(share)}")
    vi = [float(r["value"]) for s in done for r in states[s] if r["measure"] == "prompt_stats" and r["prompt"] == r["instr"]]
    vv = [float(r["value"]) for s in done for r in states[s] if r["measure"] == "prompt_stats" and r["prompt"] == "__vague__"]
    vo = [float(r["value"]) for s in done for r in states[s] if r["measure"] == "prompt_stats"
          and r["prompt"] not in (r["instr"], "__vague__")]
    out.append(f"  noise variance: instructed {ms(vi)}  other-object {ms(vo)}  vague {ms(vv)}")
    ratio = []
    for s in done:
        st = {r["prompt"]: float(r["value"]) for r in states[s] if r["measure"] == "prompt_stats"}
        instr = states[s][0]["instr"]
        ratio.append(st["__vague__"] / st[instr])
    out.append(f"  vague / instructed noise variance per state: {ms(ratio)}")
    for kind, test in (("vague->instr", lambda p, i: p.startswith("__vague__")),
                       ("other->instr", lambda p, i: p.endswith("->" + i) and not p.startswith("__vague__")),
                       ("instr->other", lambda p, i: p.startswith(i + "->"))):
        curves = defaultdict(list)
        cross = []
        for s in done:
            per = defaultdict(list)
            for r in states[s]:
                if r["measure"] == "swap" and test(r["prompt"], r["instr"]):
                    per[int(r["k"])].append(float(r["value"]))
            ks = sorted(per)
            c = [np.mean(per[k]) for k in ks]
            for k, v in zip(ks, c):
                curves[k].append(v)
            cross.append(crossing(ks, c))
        out.append(f"  swap {kind} (prompt A for j < k): position (1 = A); crossing .5 at k = {ms(cross)}")
        out.append("    " + "  ".join(f"k{k} {np.mean(v):.2f}" for k, v in sorted(curves.items())))
    for p in ("instr", "__vague__"):
        rho = defaultdict(list)
        for s in done:
            instr = states[s][0]["instr"]
            name = instr if p == "instr" else p
            vb = {int(r["k"]): float(r["value2"]) for r in states[s] if r["measure"] == "branch" and r["prompt"] == name}
            for k in vb:
                rho[k].append(1 - vb[k] / vb[0])
        out.append(f"  branch rho (1 - vb(k)/vb(0)), {p}: " + "  ".join(f"k{k} {ms(v)}" for k, v in sorted(rho.items())))


def sd35(rows, out):
    words = defaultdict(list)
    for r in rows:
        words[r["word"]].append(r)
    done = [w for w, rs in words.items() if any(r["measure"] == "word_done" for r in rs)]
    out.append(f"{len(done)} finished words")
    for w in done:
        rs = words[w]
        st = {r["prompt"]: r for r in rs if r["measure"] == "prompt_stats"}
        dec = [r for r in rs if r["measure"] == "decomp"][0]
        amb_frac = np.mean([float(r["value"]) > .5 for r in rs if r["measure"] == "sense" and r["prompt"] == "amb"])
        sw = defaultdict(dict)
        for r in rs:
            if r["measure"] == "swap":
                sw[r["prompt"]][int(r["k"])] = float(r["value2"])
        ab = sw["A->B"]
        ks = sorted(ab)
        br = {int(r["k"]): float(r["value3"]) for r in rs if r["measure"] == "branch"}
        out.append(f"  {w:9s} share {float(dec['value2']) / float(dec['value']):.2f}  amb sense-A frac {amb_frac:.2f}  "
                   f"noise var A/B/amb {float(st['A']['value']):.3f}/{float(st['B']['value']):.3f}/"
                   f"{float(st['amb']['value']):.3f}  A->B cross {crossing(ks, [ab[k] for k in ks]):.1f}  "
                   f"branch agree " + " ".join(f"k{k}:{v:.2f}" for k, v in sorted(br.items())))


def main():
    for d in sys.argv[1:]:
        out = [f"# {d}"]
        for name, fn in (("rows.csv", None), ("actions.csv", pi05)):
            path = os.path.join(d, name)
            if not os.path.exists(path):
                continue
            rows = list(csv.DictReader(open(path)))
            if fn is None:
                fn = sd35 if rows and "word" in rows[0] else images
            fn(rows, out)
        text = "\n".join(out)
        print(text)
        with open(os.path.join(d, "summary.txt"), "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
