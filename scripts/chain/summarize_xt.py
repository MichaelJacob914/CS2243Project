"""Stage 6 summary: step vs what the agent sees, on Tool Hang.

Joins stage 3 (k0 = blind step 0, k3 = step 3 that sees x_T, k5, sphere) with stage 6 (k0xt = step 0 that sees
x_T, k0kick = step 0 kick, k3blind = step 3 that cannot see x_T). Per run, from the deterministic evals:
env steps until the rolling mean of 3 evaluations first reaches 0.85 and 0.8, the mean success over
0.74-2.65M env steps (0.1-2.0M online, after the 0.64M warm start), and the final success (last 3 evals).
Writes results/chain/s6_xt/{summary.json,xt.png}.

    python scripts/chain/summarize_xt.py
"""

from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "chain", "s6_xt")
STAGES = {"s3_toolhang": ["k0", "k3", "k5", "sphere"], "s6_xt": ["k0xt", "k0kick", "k3blind"]}
LABEL = {"k0": "step 0, blind (DSRL)", "k3": "step 3, sees x_T", "k5": "step 5, sees x_T", "sphere": "step 0, sphere",
         "k0xt": "step 0, sees x_T", "k0kick": "step 0 kick, sees x_T", "k3blind": "step 3, blind"}
COLOR = {"k0": "#2c6db5", "k3": "#d6127e", "k5": "#a8551b", "sphere": "#888888",
         "k0xt": "#4f8ce0", "k0kick": "#1b9e77", "k3blind": "#ec3d93"}
DASH = {"k0xt": (0, (4, 2)), "k3blind": (0, (4, 2)), "sphere": (0, (1, 2))}


def load_runs():
    runs = {}
    for stage, arms in STAGES.items():
        files = {os.path.basename(f)[:-4]: f for f in glob.glob(os.path.join(ROOT, "results", "chain", stage, "runs", "*.csv"))}
        scr = os.path.join(os.environ.get("RUNS_ROOT", ""), "chain", stage, "adsrl", "tool_hang")
        for f in glob.glob(os.path.join(scr, "*", "eval_summary.csv")):  # live copies win
            files[os.path.basename(os.path.dirname(f))] = f
        for name, f in files.items():
            m = re.fullmatch(r"(\w+?)_s(\d+)", name)
            if m and m.group(1) in arms:
                runs[(m.group(1), int(m.group(2)))] = pd.read_csv(f)
    return runs


def metrics(df):
    det = df[df["mode"] == "det"].sort_values("env_steps")
    det = det[det.env_steps < 2.999e6]  # a final 3.00M row can be a partial eval; the common grid is every 100k
    r = det[det.env_steps > 0].copy()
    r["roll"] = r.success.rolling(3).mean()
    out = {"env_steps": int(df.env_steps.max())}
    for thr in (0.85, 0.8):
        hit = r.env_steps[r.roll >= thr]
        out[f"to{int(thr * 100)}"] = round(float(hit.iloc[0]) / 1e6, 2) if len(hit) else None
    w = r[r.env_steps <= 2.65e6]
    out["avg_0.74_2.65M"] = round(float(w.success.mean()), 3) if len(w) and w.env_steps.max() >= 2.6e6 else None
    out["final_det"] = round(float(det.success.tail(3).mean()), 3)
    return out, det


def main():
    runs = load_runs()
    os.makedirs(OUT, exist_ok=True)
    rows, curves = {}, {}
    for (arm, seed), df in sorted(runs.items()):
        rows[f"{arm}_s{seed}"], curves[(arm, seed)] = metrics(df)
        rows[f"{arm}_s{seed}"].update(arm=arm, seed=seed)
    by_arm = {}
    for arm in LABEL:
        r = [v for v in rows.values() if v["arm"] == arm]
        if not r:
            continue
        def mean(key):
            v = [x[key] for x in r]
            return round(float(np.mean(v)), 3) if all(x is not None for x in v) else None
        by_arm[arm] = {"label": LABEL[arm], "n_seeds": len(r), "env_steps_min": min(x["env_steps"] for x in r),
                       "to85_mean": mean("to85"), "to85_online_mean": None if mean("to85") is None else round(mean("to85") - 0.64, 3),
                       "to80_mean": mean("to80"), "avg_mean": mean("avg_0.74_2.65M"), "final_det_mean": mean("final_det"),
                       "to85": [x["to85"] for x in sorted(r, key=lambda x: x["seed"])]}  # fmt: skip
    json.dump({"by_arm": by_arm, "runs": rows}, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for arm, v in by_arm.items():
        print(f"{v['label']:>24}: to0.85 {v['to85']} (online mean {v['to85_online_mean']}), avg {v['avg_mean']}, "
              f"final {v['final_det_mean']} ({v['n_seeds']} seeds, >= {v['env_steps_min'] / 1e6:.2f}M)")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for arm in ("k0", "k0xt", "k0kick", "k3", "k3blind"):
        cs = [curves[(a, s)] for (a, s) in curves if a == arm]
        if not cs:
            continue
        grids = [dict(zip((c.env_steps / 1e6).round(2), c.success)) for c in cs]
        common = sorted(set.intersection(*[set(g) for g in grids]))
        y = [np.mean([g[x] for g in grids]) for x in common]
        ax.plot(common, y, color=COLOR[arm], ls=DASH.get(arm, "-"), lw=2, label=f"{LABEL[arm]} ({len(cs)} seeds)")
    ax.axvline(0.64, color="0.7", lw=0.8)
    ax.set(xlabel="env steps (M, incl. 0.64M warm start)", ylabel="Tool Hang success (det, seed mean)", ylim=(0, 1))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "xt.png"), dpi=150)


if __name__ == "__main__":
    main()
