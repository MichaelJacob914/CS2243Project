"""Summary and verdict of the stage 1 reach screen (scripts/chain/screen_reach.py).

For each task it reads <dir>/<task>_state.csv and <dir>/<task>_rollout.csv and answers three questions:

  reach     Can noise injected inside the chain push the action outside what the base policy produces, or do the
            remaining denoising steps erase it? -> largest out_frac over the scales, per step.
  clean-up  At the same displacement of the action, does an in-chain late step keep more task success under
            random noise than a raw residual on the final action (step K)? -> success at matched shift.
  verdict   "late in-chain steering reaches outside and keeps success" / "erased" / "no better than a residual".

Writes <dir>/summary.json and <dir>/screen_<task>.png. Always exits 0 when the inputs exist: the verdict is a
finding, not a pass/fail gate.

    python scripts/chain/summarize_screen.py results/chain/s1_screen
"""
import csv
import json
import os
import sys

import numpy as np

REACH = 0.25  # "reaches outside": a quarter of the steered chunks lie outside the base policy's sample cloud


def read(path):
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append({k: (v if k in ("task", "mode") else float(v)) for k, v in r.items()})
    return rows


def summarize(task, d):
    st = read(os.path.join(d, f"{task}_state.csv"))
    ro = read(os.path.join(d, f"{task}_rollout.csv"))
    K = int(st[0]["K"])
    base = next(r["success"] for r in ro if r["mode"] == "gauss")
    out = {"task": task, "K": K, "base_success": base, "steps": {}}
    res = sorted([r for r in ro if r["mode"] == "box" and int(r["k"]) == K], key=lambda r: r["shift"])
    res_shift, res_succ = np.array([r["shift"] for r in res]), np.array([r["success"] for r in res])
    for k in sorted({int(r["k"]) for r in st}):
        s_rows = sorted([r for r in st if int(r["k"]) == k], key=lambda r: r["c"])
        r_rows = sorted([r for r in ro if r["mode"] == "box" and int(r["k"]) == k], key=lambda r: r["c"])
        e = {
            "max_out_frac": max(r["out_frac"] for r in s_rows),
            "out_frac_by_c": {f"{r['c']:g}": round(r["out_frac"], 3) for r in s_rows},
            "shift_by_c": {f"{r['c']:g}": round(r["shift"], 4) for r in s_rows},
            "rollout": [{"c": r["c"], "shift": round(r["shift"], 4), "success": r["success"]} for r in r_rows],
        }
        if k < K and len(res) >= 2:
            # success of the raw residual at the same displacement, by linear interpolation in shift
            adv = []
            for r in r_rows:
                if res_shift[0] <= r["shift"] <= res_shift[-1]:
                    adv.append({"c": r["c"], "shift": round(r["shift"], 4), "success": r["success"],
                                "residual_success_at_shift": round(float(np.interp(r["shift"], res_shift, res_succ)), 3)})
            e["vs_residual_at_matched_shift"] = adv
        out["steps"][str(k)] = e

    # The same comparison at matched off-distribution share (out_frac of the same (k, c) cell). Matched shift alone
    # favours in-chain noise because the remaining denoising pulls the chunk back toward the policy's samples.
    st_key = {(int(r["k"]), r["c"]): r for r in st}
    res_out = sorted((st_key[(K, r["c"])]["out_frac"], r["success"]) for r in res if (K, r["c"]) in st_key)
    ro_x, ro_y = np.array([a for a, _ in res_out]), np.array([b for _, b in res_out])
    for k in map(int, out["steps"]):
        if k >= K:
            continue
        adv = []
        for r in ro:
            if r["mode"] == "box" and int(r["k"]) == k and (k, r["c"]) in st_key:
                o = st_key[(k, r["c"])]["out_frac"]
                if len(ro_x) >= 2 and ro_x[0] <= o <= ro_x[-1]:
                    adv.append({"c": r["c"], "out_frac": round(o, 3), "success": r["success"],
                                "residual_success_at_out_frac": round(float(np.interp(o, ro_x, ro_y)), 3)})
        out["steps"][str(k)]["vs_residual_at_matched_out_frac"] = adv

    late = [k for k in map(int, out["steps"]) if K / 2 <= k < K]
    reach_late = max((out["steps"][str(k)]["max_out_frac"] for k in late), default=0.0)
    gains = [a["success"] - a["residual_success_at_shift"] for k in late
             for a in out["steps"][str(k)].get("vs_residual_at_matched_shift", [])]
    out["late_steps"] = late
    out["late_max_out_frac"] = round(reach_late, 3)
    out["residual_max_out_frac"] = round(out["steps"][str(K)]["max_out_frac"], 3)
    out["late_best_gain_over_residual_at_matched_shift"] = round(max(gains), 3) if gains else None
    gains_o = [a["success"] - a["residual_success_at_out_frac"] for k in late
               for a in out["steps"][str(k)].get("vs_residual_at_matched_out_frac", [])]
    out["late_best_gain_over_residual_at_matched_out_frac"] = round(max(gains_o), 3) if gains_o else None
    if reach_late < REACH:
        out["verdict"] = "erased: in-chain noise at late steps does not leave the base policy's sample cloud"
    elif gains_o and max(gains_o) >= 0.05:
        out["verdict"] = "late in-chain steering keeps more success than a raw residual at the same off-distribution share"
    elif gains and max(gains) >= 0.05:
        out["verdict"] = ("late in-chain noise keeps more success than a residual at the same displacement only because it "
                          "stays closer to the policy's own samples; at the same off-distribution share it is no better")
    else:
        out["verdict"] = "late in-chain steering is no better than a raw residual under random noise"
    return out, st, ro


def plot(task, st, ro, K, base, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ks = sorted({int(r["k"]) for r in st})
    cmap = plt.get_cmap("viridis")
    col = {k: ("#c0392b" if k == K else cmap(0.9 * i / max(len(ks) - 2, 1))) for i, k in enumerate(ks)}
    lab = {k: (f"step {K} (residual)" if k == K else f"step {k}") for k in ks}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    for k in ks:
        s = sorted([r for r in st if int(r["k"]) == k], key=lambda r: r["c"])
        ax[0].plot([r["amp"] for r in s], [r["shift"] for r in s], "o-", color=col[k], label=lab[k], lw=2 if k == K else 1.3)
        ax[1].plot([r["shift"] for r in s], [r["out_frac"] for r in s], "o-", color=col[k], lw=2 if k == K else 1.3)
        r_ = sorted([r for r in ro if r["mode"] == "box" and int(r["k"]) == k], key=lambda r: r["shift"])
        ax[2].errorbar([r["shift"] for r in r_], [r["success"] for r in r_], yerr=[r["se"] for r in r_], fmt="o-",
                       color=col[k], lw=2 if k == K else 1.3, capsize=2)
    ax[0].set(xscale="log", yscale="log", xlabel="size of the injected perturbation (scale x gain at that step)",
              ylabel="displacement of the final action chunk")
    ax[1].set(xscale="log", xlabel="displacement of the final action chunk",
              ylabel="share of chunks outside the base policy's samples")
    ax[1].axhline(REACH, color="0.6", ls=":", lw=1)
    ax[2].set(xscale="log", xlabel="displacement of the final action chunk (rollouts)", ylabel="success with random noise")
    ax[2].axhline(base, color="0.4", ls="--", lw=1)
    ax[2].text(ax[2].get_xlim()[0], base, " base policy", va="bottom", fontsize=8, color="0.3")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8, ncol=2)
    fig.suptitle(f"{task} (K = {K}): random steering noise at step k, no RL")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(d):
    summary = {}
    for task in ("can", "square", "transport"):
        if not (os.path.exists(os.path.join(d, f"{task}_state.csv")) and os.path.exists(os.path.join(d, f"{task}_rollout.csv"))):
            print(f"[skip] {task}: csv missing")
            continue
        out, st, ro = summarize(task, d)
        summary[task] = out
        plot(task, st, ro, out["K"], out["base_success"], os.path.join(d, f"screen_{task}.png"))
        print(f"{task}: base {out['base_success']:.3f}; late steps {out['late_steps']} max out_frac {out['late_max_out_frac']} "
              f"(residual {out['residual_max_out_frac']}); best gain over residual at matched shift "
              f"{out['late_best_gain_over_residual_at_matched_shift']}; at matched off-distribution share "
              f"{out['late_best_gain_over_residual_at_matched_out_frac']}\n  VERDICT: {out['verdict']}")
    if not summary:
        return 1
    json.dump(summary, open(os.path.join(d, "summary.json"), "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
