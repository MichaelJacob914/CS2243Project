"""Stage 2 summary: final success of every obstacle-avoidance run by reward (route vs gate) and steering step.

Reads results/chain/s2_avoid/runs/<set>_<task>_k<k>_s<seed>.csv (eval_summary.csv copies) and the calibration
json. Final success = mean of the last 3 deterministic evals; "early" = mean success over the dense evals right after
the warm start (how fast it learns); steps_to_80 = first eval at or above 0.8.
Writes summary_<set>.json and avoid_<set>.png in results/chain/s2_avoid/.

    python scripts/chain/summarize_avoid.py m1
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "chain", "s2_avoid")


EARLY = (4000, 14000)  # env steps: the dense-eval window right after the 4,000-step warm start


def load_run(path):
    rows = [r for r in csv.DictReader(open(path)) if r["mode"] == "det"]
    steps = np.array([int(r["env_steps"]) for r in rows])
    succ = np.array([float(r["success"]) for r in rows])
    return steps, succ


def main(set_name):
    runs = {}
    for p in sorted(glob.glob(os.path.join(RES, "runs", f"{set_name}_*_k*_s*.csv"))):
        m = re.match(rf"{set_name}_(.+)_k(\d+)_s(\d+)\.csv", os.path.basename(p))
        steps, succ = load_run(p)
        if len(succ) < 4:
            continue
        early = (steps > EARLY[0]) & (steps <= EARLY[1])
        late = steps > EARLY[1]
        first = steps[np.argmax(succ >= 0.8)] if (succ >= 0.8).any() else None
        runs.setdefault((m.group(1), int(m.group(2))), []).append(
            {"seed": int(m.group(3)), "final": float(succ[late][-3:].mean()) if late.sum() >= 3 else float(succ[-3:].mean()),
             "early": float(succ[early].mean()) if early.any() else float("nan"),
             "steps_to_80": None if first is None else int(first), "last_step": int(steps[-1])})  # fmt: skip
    calib = json.load(open(os.path.join(RES, "calib", f"calib_{set_name}.json")))
    tol_path = os.path.join(RES, f"gate_tol_{set_name}.json")
    gate = json.load(open(tol_path)) if os.path.exists(tol_path) else {"base_success_at_tol": float("nan")}
    out = {"set": set_name, "early_window_env_steps": list(EARLY), "gate": gate, "tasks": {}}
    for task in sorted({t for t, _ in runs}):
        base = calib["route_success"].get(task) if task.startswith("route") else (gate["base_success_at_tol"] if task == "gate" else calib["goal"])
        rows = []
        for (t, k), rs in sorted(runs.items()):
            if t != task:
                continue
            f, a = np.array([r["final"] for r in rs]), np.array([r["early"] for r in rs])
            rows.append({"k": k, "n_seeds": len(rs), "final_mean": round(float(f.mean()), 4), "final_seeds": [round(float(v), 3) for v in f],
                         "early_mean": round(float(np.nanmean(a)), 4), "early_seeds": [round(float(v), 3) for v in a],
                         "steps_to_80": [r["steps_to_80"] for r in rs], "last_step": [r["last_step"] for r in rs]})  # fmt: skip
        best = max(rows, key=lambda r: r["final_mean"])
        fastest = max(rows, key=lambda r: r["early_mean"])
        out["tasks"][task] = {"base_success": base, "by_step": rows, "best_final_step": best["k"], "best_early_step": fastest["k"]}
        print(f"{task} (no RL: {base:.2f}):")
        for r in rows:
            print(f"  step {r['k']:>2}: final {r['final_mean']:.3f} {r['final_seeds']}  early {r['early_mean']:.3f} {r['early_seeds']}  steps to 0.8: {r['steps_to_80']}")
    json.dump(out, open(os.path.join(RES, f"summary_{set_name}.json"), "w"), indent=1)
    if not out["tasks"]:
        print("no finished runs yet")
        return 1

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tasks = list(out["tasks"])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharey=True)
    colors = {"gate": "#c0392b"}
    for ax, key, label in zip(axes, ("final_mean", "early_mean"), ("final success (last 3 evals)", f"mean success, env steps {EARLY[0]}-{EARLY[1]} (learning speed)")):
        for task in tasks:
            rows = out["tasks"][task]["by_step"]
            c = colors.get(task, "#1f4e79")
            ax.plot([r["k"] for r in rows], [r[key] for r in rows], "o-", color=c, lw=2,
                    label=f"{task} reward" + (" (which gap)" if task.startswith("route") else " (how centred)" if task == "gate" else ""))
            seeds_key = "final_seeds" if key == "final_mean" else "early_seeds"
            for r in rows:
                ax.plot([r["k"]] * len(r[seeds_key]), r[seeds_key], ".", color=c, alpha=0.45, ms=5)
            ax.axhline(out["tasks"][task]["base_success"], color=c, ls=":", lw=1)
        ax.set(xlabel="steering step k (0 = DSRL, 19 = last)", ylabel=label, ylim=(-0.02, 1.02))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"Obstacle avoidance, policy {set_name.upper()}: same frozen policy, two rewards (dotted = no RL)")
    fig.tight_layout()
    fig.savefig(os.path.join(RES, f"avoid_{set_name}.png"), dpi=150)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "m1"))
