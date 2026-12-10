"""Stage 3 summary: Tool Hang arms (k0 = DSRL, k3, k5, sphere-k0) from the selected weak base.

Reads each run's eval_summary.csv (from the run dirs, falling back to results/chain/s3_toolhang/runs) and writes
results/chain/s3_toolhang/summary.json and toolhang.png. Per arm and seed: the base level (first stochastic eval),
the final success (mean of the last 3 deterministic and stochastic evals), the best deterministic eval, and the env
steps until the deterministic success first reaches base + 0.2.

    python scripts/chain/summarize_toolhang.py
"""

from __future__ import annotations

import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "chain", "s3_toolhang")
ARMS = ["k0", "k3", "k5", "sphere"]
LABEL = {"k0": "step 0 (DSRL)", "k3": "step 3", "k5": "step 5", "sphere": "step 0, normal-size noise"}
COLOR = {"k0": "#1f4e79", "k3": "#27ae60", "k5": "#8e44ad", "sphere": "#c0392b"}


def load_runs():
    scr = os.path.join(os.environ.get("RUNS_ROOT", ""), "chain", "s3_toolhang", "adsrl", "tool_hang")
    files = {}
    for f in glob.glob(os.path.join(OUT, "runs", "*.csv")):
        files[os.path.basename(f)[:-4]] = f
    for f in glob.glob(os.path.join(scr, "*", "eval_summary.csv")):  # live copies win
        files[os.path.basename(os.path.dirname(f))] = f
    runs = {}
    for name, f in sorted(files.items()):
        m = re.fullmatch(r"(k0|k3|k5|sphere)_s(\d+)", name)
        if m:
            runs[(m.group(1), int(m.group(2)))] = pd.read_csv(f)
    return runs


def main():
    runs = load_runs()
    if not runs:
        sys.exit("no Tool Hang runs found")
    sel = json.load(open(os.path.join(OUT, "selected.json"))) if os.path.exists(os.path.join(OUT, "selected.json")) else None
    rows = {}
    for (arm, seed), df in runs.items():
        det = df[df["mode"] == "det"].sort_values("env_steps")
        sto = df[df["mode"] == "stoch"].sort_values("env_steps")
        base = float(sto["success"].iloc[0]) if len(sto) else float("nan")
        target = base + 0.2
        hit = det[det["success"] >= target]
        rows[f"{arm}_s{seed}"] = {
            "arm": arm, "seed": seed, "env_steps": int(df["env_steps"].max()), "base_stoch": base,
            "final_det": float(det["success"].tail(3).mean()) if len(det) else float("nan"),
            "final_stoch": float(sto["success"].tail(3).mean()) if len(sto) else float("nan"),
            "best_det": float(det["success"].max()) if len(det) else float("nan"),
            "steps_to_base_plus_0.2": int(hit["env_steps"].iloc[0]) if len(hit) else None,
        }  # fmt: skip
    by_arm = {}
    for arm in ARMS:
        r = [v for v in rows.values() if v["arm"] == arm]
        if r:
            by_arm[arm] = {"n_seeds": len(r), "final_det_mean": float(np.mean([x["final_det"] for x in r])),
                           "final_stoch_mean": float(np.mean([x["final_stoch"] for x in r])),
                           "env_steps_min": min(x["env_steps"] for x in r)}  # fmt: skip
    out = {"selected_base": sel and {k: sel[k] for k in ("ckpt", "epoch", "success", "rule")}, "by_arm": by_arm, "runs": rows}
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for arm, v in by_arm.items():
        print(f"{LABEL[arm]:>28}: final det {v['final_det_mean']:.3f}, stoch {v['final_stoch_mean']:.3f} "
              f"({v['n_seeds']} seed(s), >= {v['env_steps_min'] / 1e6:.2f}M steps)")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for (arm, seed), df in sorted(runs.items()):
        for a_, mode in zip(ax, ("det", "stoch")):
            d = df[df["mode"] == mode].sort_values("env_steps")
            a_.plot(d["env_steps"] / 1e6, d["success"], "-", color=COLOR[arm], lw=1.4, alpha=0.9,
                    label=LABEL[arm] if seed == min(s for a, s in runs if a == arm) else None)
    if sel:
        for a_ in ax:
            a_.axhline(sel["success"], color="0.5", ls=":", lw=1)
    for a_, mode in zip(ax, ("deterministic actor", "stochastic actor")):
        a_.set(xlabel="env steps (M)", title=mode)
        a_.spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Tool Hang success")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Tool Hang from a weak base" + (f" (base {sel['success']:.2f}, epoch {sel['epoch']})" if sel else ""))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "toolhang.png"), dpi=150)


if __name__ == "__main__":
    main()
