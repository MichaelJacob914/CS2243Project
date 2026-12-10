"""Stage 5 summary: multi-task steering of pi0.5 on LIBERO-90 with held-out tasks (scripts/chain/s5_loto.sh).

Reads each run's eval_tasks.csv (from the run dirs, falling back to results/chain/s5_loto/runs) and the plain-policy
reference results/chain/s5_loto/base_eval_qf10.csv; writes results/chain/s5_loto/summary.json and loto.png.
Per arm (k0 = standard DSRL, k3 = steer at step 3):
  - training tasks: success of each (fold, task) at the end (mean of the last 3 deterministic evals) and the env
    steps until the mean over a run's training tasks first reaches 0.8;
  - held-out tasks: the same end-of-run success, next to the plain policy's success on that task.
Works on unfinished runs (uses whatever evals exist).

    python scripts/chain/summarize_loto.py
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
OUT = os.environ.get("S5_OUT") or os.path.join(ROOT, "results", "chain", "s5_loto")  # S5_OUT: for dry runs
ARMS = ["k0", "k3"]
LABEL = {"k0": "step 0 (DSRL)", "k3": "step 3"}
COLOR = {"k0": "#1f4e79", "k3": "#27ae60"}
THRESHOLD = 0.8


def load_runs():
    scr = os.path.join(os.environ.get("RUNS_ROOT", ""), "pi05", "s5_loto")
    files = {}
    for f in glob.glob(os.path.join(OUT, "runs", "*.csv")):
        files[os.path.basename(f)[:-4]] = f
    for f in glob.glob(os.path.join(scr, "*", "eval_tasks.csv")):  # live copies win
        files[os.path.basename(os.path.dirname(f))] = f
    runs = {}
    for name, f in sorted(files.items()):
        m = re.fullmatch(r"loto_([A-Z])_(k\d+)_s(\d+)", name)
        if m:
            df = pd.read_csv(f)
            runs[(m.group(1), m.group(2), int(m.group(3)))] = df[df["mode"] == "det"]
    return runs


def final(df):
    """Mean success over the last 3 evals (fewer if the run is younger); the step-0 eval of the untrained agent is
    left out unless it is the only one."""
    d = df.sort_values("env_steps")
    d = d[d["env_steps"] > 0] if (d["env_steps"] > 0).any() else d
    return float(d["success"].tail(3).mean())


def main():
    runs = load_runs()
    if not runs:
        sys.exit("no stage 5 runs found")
    base = {}
    bpath = os.path.join(OUT, "base_eval_qf10.csv")
    if os.path.exists(bpath):
        base = {int(r.task_id): float(r.success) for r in pd.read_csv(bpath).itertuples()}

    per_run, seen_rows, held_rows = {}, [], []
    for (fold, arm, seed), df in runs.items():
        seen, held = df[df["heldout"] == 0], df[df["heldout"] == 1]
        curve = seen.groupby("env_steps")["success"].mean()
        hit = curve[(curve.index > 0) & (curve >= THRESHOLD)]
        per_run[f"{fold}_{arm}_s{seed}"] = {
            "fold": fold, "arm": arm, "seed": seed, "env_steps": int(df["env_steps"].max()),
            "n_evals": int(df["env_steps"].nunique()),
            "seen_final": float(np.mean([final(g) for _, g in seen.groupby("task_id")])),
            "heldout_final": float(np.mean([final(g) for _, g in held.groupby("task_id")])) if len(held) else None,
            f"seen_steps_to_{THRESHOLD}": int(hit.index[0]) if len(hit) else None,
            "seen_curve": {int(s): float(v) for s, v in curve.items()},
            "heldout_curve": {int(s): float(v) for s, v in held.groupby("env_steps")["success"].mean().items()},
        }  # fmt: skip
        for t, g in seen.groupby("task_id"):
            seen_rows.append({"fold": fold, "arm": arm, "seed": seed, "task": int(t), "final": final(g)})
        for t, g in held.groupby("task_id"):
            g0 = g[g["env_steps"] == 0]
            held_rows.append({"fold": fold, "arm": arm, "seed": seed, "task": int(t), "final": final(g),
                              "untrained": float(g0["success"].iloc[0]) if len(g0) else None,
                              "base": base.get(int(t))})  # fmt: skip

    held_df, seen_df = pd.DataFrame(held_rows), pd.DataFrame(seen_rows)
    by_arm, held_tasks = {}, {}
    for arm in ARMS:
        r = [v for v in per_run.values() if v["arm"] == arm]
        if not r:
            continue
        steps = [v[f"seen_steps_to_{THRESHOLD}"] for v in r]
        h = held_df[held_df["arm"] == arm] if len(held_df) else held_df
        by_arm[arm] = {
            "n_runs": len(r), "env_steps_min": min(v["env_steps"] for v in r),
            "seen_final_mean": float(np.mean([v["seen_final"] for v in r])),
            f"seen_steps_to_{THRESHOLD}": steps,
            "heldout_final_mean": float(h["final"].mean()) if len(h) else None,
            "heldout_base_mean": float(h["base"].mean()) if len(h) and h["base"].notna().all() else None,
            "heldout_tasks_above_base": int((h["final"] > h["base"]).sum()) if len(h) and h["base"].notna().all() else None,
            "heldout_n_tasks": int(h["task"].nunique()) if len(h) else 0,
        }  # fmt: skip
    if len(held_df):
        for t, g in held_df.groupby("task"):
            held_tasks[int(t)] = {"base": base.get(int(t)),
                                  **{arm: float(g[g["arm"] == arm]["final"].mean()) for arm in ARMS if (g["arm"] == arm).any()}}
    paired = [v["k3"] - v["k0"] for v in held_tasks.values() if "k0" in v and "k3" in v]
    out = {"threshold": THRESHOLD, "base": base, "by_arm": by_arm, "heldout_by_task": held_tasks,
           "heldout_k3_minus_k0": {"n_tasks": len(paired), "mean": float(np.mean(paired)) if paired else None,
                                   "k3_better_on": int(sum(d > 0 for d in paired))},
           "runs": per_run}  # fmt: skip
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    for arm, v in by_arm.items():
        print(f"{LABEL[arm]:>14}: training tasks {v['seen_final_mean']:.3f} | held-out {v['heldout_final_mean']} "
              f"(plain policy {v['heldout_base_mean']}) | steps to {THRESHOLD} on training tasks {v[f'seen_steps_to_{THRESHOLD}']} "
              f"| {v['n_runs']} runs, >= {v['env_steps_min'] / 1e6:.2f}M steps")
    for t, v in sorted(held_tasks.items()):
        print(f"  held-out task {t}: plain {v.get('base')}  k0 {v.get('k0')}  k3 {v.get('k3')}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    for name, v in sorted(per_run.items()):
        for a_, key in zip(ax[:2], ("seen_curve", "heldout_curve")):
            c = v[key]
            if c:
                a_.plot(np.array(sorted(c)) / 1e6, [c[s] for s in sorted(c)], "-", color=COLOR[v["arm"]], lw=1.0, alpha=0.45)
    for arm in ARMS:  # mean over runs at the steps every run of the arm has reached
        for a_, key in zip(ax[:2], ("seen_curve", "heldout_curve")):
            cs = [v[key] for v in per_run.values() if v["arm"] == arm and v[key]]
            common = sorted(set.intersection(*[set(c) for c in cs])) if cs else []
            if common:
                a_.plot(np.array(common) / 1e6, [np.mean([c[s] for c in cs]) for s in common], "-o", ms=3,
                        color=COLOR[arm], lw=2.2, label=LABEL[arm])
    if held_tasks and all(v.get("base") is not None for v in held_tasks.values()):
        ax[1].axhline(np.mean([v["base"] for v in held_tasks.values()]), color="0.4", ls=":", lw=1.2)
        ax[1].text(0.02, np.mean([v["base"] for v in held_tasks.values()]) + 0.015, "plain policy", color="0.4",
                   fontsize=8, transform=ax[1].get_yaxis_transform())
    ax[0].set(xlabel="env steps (M)", ylabel="success", title="training tasks (6 per run)", ylim=(0, 1.02))
    ax[1].set(xlabel="env steps (M)", title="held-out tasks (2 per run, never trained on)", ylim=(0, 1.02))
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    tasks = sorted(held_tasks)
    x = np.arange(len(tasks))
    for j, (key, lab, col) in enumerate([("base", "plain policy", "0.6"), ("k0", LABEL["k0"], COLOR["k0"]),
                                         ("k3", LABEL["k3"], COLOR["k3"])]):
        vals = [held_tasks[t].get(key) for t in tasks]
        if any(v is not None for v in vals):
            ax[2].bar(x + (j - 1) * 0.27, [v if v is not None else 0 for v in vals], 0.26, color=col, label=lab)
    ax[2].set_xticks(x)
    ax[2].set_xticklabels([f"task {t}" for t in tasks], fontsize=8)
    ax[2].set(title="each task when held out (end of run)", ylim=(0, 1.02))
    ax[2].legend(frameon=False, fontsize=8)
    for a_ in ax:
        a_.spines[["top", "right"]].set_visible(False)
    fig.suptitle("pi0.5 on LIBERO-90: one steering agent for six tasks, tested on two it never trained on")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "loto.png"), dpi=150)


if __name__ == "__main__":
    main()
