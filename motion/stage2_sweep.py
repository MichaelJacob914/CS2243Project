"""Stage 2 on the gait model: seed-matched sweep of the sampling steps at which a steering term acts, with its
strength swept at every step. Two tasks, both on real Wang2023 clips (9 people, walking and running at several speeds).

  speed   The paper's downstream task 3. A person's clip at a base speed gets another measured speed (forward pelvis
          velocity fixed to it), the rest is regenerated. The steering term under study is the paper's ANCHOR to the
          base clip. Baseline = the paper's setting (anchor at all 50 steps, step size 0.02). Scored against the same
          person's measured clips at the target speed (cadence, stride length, peak force).
  force   A second goal with a different target feature: cap the peak vertical ground force at 85 % of the clip's
          own peak, speed unchanged. Base pipeline for every arm: speed channels fixed + anchor at steps 10-24 (which
          equalled the every-step anchor in the first job). The steering term under study is the FORCE CAP.
          Scored against the seed-matched run without the cap: how much of the asked reduction is reached, how much
          the motion and cadence change, and whether the result still supports body weight.

Arms: one step k alone (15 values of k) x 4 strengths, blocks of steps x 2 strengths, and no steering.
All arms of a seed share the same noise. Results are appended to <out>/<task>_s<seed>.jsonl, one line per arm, so a
requeued job continues where it stopped.

Run:  python -I motion/stage2_sweep.py --gd-root <clone> --features <gd_features/v1> --out <dir> --task speed --seed 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch

import gd
import smoke

SINGLE = (0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 49)
SINGLE_SCALES = (1.0, 4.0, 16.0, 64.0)
BLOCKS = {"0-4": range(0, 5), "5-9": range(5, 10), "10-14": range(10, 15), "15-19": range(15, 20), "20-24": range(20, 25),
          "25-49": range(25, 50), "0-9": range(0, 10), "10-24": range(10, 25), "5-24": range(5, 25), "0-24": range(0, 25),
          "0-49": range(0, 50)}
BLOCK_SCALES = {"0-49": (0.25, 1.0, 4.0), "10-24": (0.25, 1.0, 4.0)}
WALK, RUN = (18, 27, 36, 45, 54), (63, 81, 99)
BASE_LR, N_ITER, CAP = 0.02, 5, 0.85
FOLLOW = [i for i in range(63) if i not in gd.VEL_OR_FORCE_COLS and i not in gd.PELVIS_VEL_COLS]


def arms(dry=False):
    out = [("none", (), 0.0)]
    for name, steps in BLOCKS.items():
        for sc in BLOCK_SCALES.get(name, (1.0, 4.0)):
            out.append((name, tuple(steps), sc))
    for k in SINGLE:
        for sc in SINGLE_SCALES:
            out.append((f"k{k}", (k,), sc))
    return [out[0], out[1], out[-1]] if dry else out


def anchor_parts(model, x_raw: torch.Tensor, groups):
    """value (normalised), mask on the pelvis-velocity channels, per-sample threshold (30 % of each channel's range
    within the sample's group, upstream's rule) and the channel weights of the anchor."""
    value = model.normalize(x_raw)
    mask = torch.zeros_like(value)
    mask[..., gd.PELVIS_VEL_COLS] = 1.0
    thd = torch.zeros((len(value), 1, 63), device=value.device)
    for g in sorted(set(groups)):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        v = value[idx]
        thd[idx, 0] = 0.3 * (v.amax(dim=(0, 1)) - v.amin(dim=(0, 1)))
    weight = torch.ones(63, device=value.device)
    weight[gd.VEL_OR_FORCE_COLS] = 0.0
    return value, mask, thd, weight


def run_chunks(model, seed, n, chunk, fn):
    """fn(a, b, generator) -> tensor for samples a..b. One generator per chunk, so every arm sees the same noise."""
    outs = []
    for ci, a in enumerate(range(0, n, chunk)):
        g = torch.Generator().manual_seed(1_000_003 * seed + ci)
        outs.append(fn(a, min(a + chunk, n), g).cpu())
    return torch.cat(outs)


def person_mean(v, owner):
    return {p: float(np.nanmean(v[[i for i, o in enumerate(owner) if o == p]])) for p in sorted(set(owner))}


# --------------------------------------------------------------------------------------------- speed task
def build_speed(model, windows, heights, meas, n_base, dry):
    rows = []                                                     # (pair, person, window raw with target speed)
    for act, tags in (("walk", WALK), ("run", RUN)):
        for b in tags:
            for t in tags:
                if b == t or (dry and (b, t) not in ((36, 54), (81, 99))):
                    continue
                for p in sorted(windows[(act, b)]):
                    if p not in meas[(act, t)] or p not in meas[(act, b)]:
                        continue
                    ratio = meas[(act, t)][p]["speed"] / meas[(act, b)][p]["speed"]
                    for w in windows[(act, b)][p][::2][:n_base]:
                        w = w.copy()
                        w[:, gd.IDX["pelvis_tx"]] *= ratio
                        rows.append(((act, b, t), p, w))
    if dry:
        rows = rows[:6]
    x = torch.from_numpy(np.stack([r[2] for r in rows]))
    return rows, x


def score_speed(model, rows, out_norm, value, heights, meas):
    win = model.unnormalize(out_norm.to(model.device)).cpu().numpy()
    h = np.array([heights[r[1]] for r in rows])
    f = smoke.feats(win, h)
    f["newton"] = gd.newton_residual(win, h)
    drift = (out_norm - value.cpu())[..., FOLLOW].abs().mean(dim=(1, 2)).numpy()
    pairs = {}
    for pair in sorted(set(r[0] for r in rows)):
        idx = [i for i, r in enumerate(rows) if r[0] == pair]
        own = [rows[i][1] for i in idx]
        act, b, t = pair
        rec = {"n": len(idx), "drift": float(drift[idx].mean()), "newton": float(f["newton"][idx].mean()),
               "no_gait": int(np.isnan(f["step_time_s"][idx]).sum())}
        for k in ("cadence_spm", "stride_length", "peak_vgrf_bw", "mode"):
            pm = person_mean(f[k][idx], own)
            d = np.array([pm[p] - meas[(act, t)][p][k] for p in pm])
            rec[k] = float(np.nanmean(list(pm.values())))
            rec[k + "_mae"], rec[k + "_bias"] = float(np.nanmean(np.abs(d))), float(np.nanmean(d))
        rec["locked_cadence_mae"] = float(np.mean([abs(meas[(act, b)][p]["cadence_spm"] - meas[(act, t)][p]["cadence_spm"])
                                                   for p in sorted(set(own))]))
        rec["measured_cadence"] = float(np.mean([meas[(act, t)][p]["cadence_spm"] for p in sorted(set(own))]))
        pairs[f"{act}:{b}->{t}"] = rec

    def agg(act, key):
        v = [r[key] for k, r in pairs.items() if k.startswith(act)]
        return float(np.mean(v)) if v else float("nan")
    summ = {f"{act}_{key}": agg(act, key) for act in ("walk", "run")
            for key in ("cadence_spm_mae", "stride_length_mae", "peak_vgrf_bw_mae", "drift", "newton", "locked_cadence_mae", "mode_mae")}
    summ["no_gait"] = int(sum(r["no_gait"] for r in pairs.values()))
    return pairs, summ


# --------------------------------------------------------------------------------------------- force task
def build_force(model, windows, n_base, dry):
    rows = []
    for act, tags in (("walk", WALK), ("run", RUN)):
        for t in tags:
            for p in sorted(windows[(act, t)]):
                for w in windows[(act, t)][p][::2][:n_base]:
                    rows.append(((act, t), p, w))
    if dry:
        rows = rows[:6]
    return rows, torch.from_numpy(np.stack([r[2] for r in rows]))


def force_cap_guide(model, x_raw: torch.Tensor):
    """Loss = sum over frames and feet of relu(F - cap)^2 in normalised units; cap = CAP x the clip's own peak."""
    ir, il = gd.IDX["calcn_r_force_vy"], gd.IDX["calcn_l_force_vy"]
    peak = torch.maximum(x_raw[..., ir].amax(1), x_raw[..., il].amax(1)).to(model.device)      # (B,) N per kg
    sc, mn = torch.zeros(63, device=model.device), torch.zeros(63, device=model.device)
    sc[model.norm_cols], mn[model.norm_cols] = model.scale, model.min
    cap_r, cap_l = CAP * peak * sc[ir] + mn[ir], CAP * peak * sc[il] + mn[il]

    def f(x0):
        return (torch.relu(x0[..., ir] - cap_r[:, None]) ** 2 + torch.relu(x0[..., il] - cap_l[:, None]) ** 2).sum(1)
    return f, peak.cpu().numpy() / gd.G


def force_feats(model, out_norm, rows, heights):
    win = model.unnormalize(out_norm.to(model.device)).cpu().numpy()
    h = np.array([heights[r[1]] for r in rows])
    f = smoke.feats(win, h)
    f["newton"] = gd.newton_residual(win, h)
    f["mean_vertical_bw"] = (win[:, :, gd.IDX["calcn_r_force_vy"]] + win[:, :, gd.IDX["calcn_l_force_vy"]]).mean(1) / gd.G
    return f


def score_force(model, rows, out_norm, ref_norm, f_ref, peak_orig, heights):
    f = force_feats(model, out_norm, rows, heights)
    kin = [i for i in gd.KINEMATIC_COLS if i not in gd.VEL_OR_FORCE_COLS]
    drift = (out_norm - ref_norm)[..., kin].abs().mean(dim=(1, 2)).numpy()
    asked = (1.0 - CAP) * peak_orig                                # reduction asked for, in body weights
    hit = (f_ref["peak_vgrf_bw"] - f["peak_vgrf_bw"]) / asked
    rec = {}
    for act in ("walk", "run"):
        idx = [i for i, r in enumerate(rows) if r[0][0] == act]
        if not idx:
            continue
        with np.errstate(all="ignore"):
            rec[act] = {"n": len(idx), "target_hit": float(np.mean(hit[idx])),
                        "peak_bw": float(np.mean(f["peak_vgrf_bw"][idx])), "peak_bw_ref": float(np.mean(f_ref["peak_vgrf_bw"][idx])),
                        "cap_bw": float(np.mean(CAP * peak_orig[idx])),
                        "under_cap_frac": float(np.mean(f["peak_vgrf_bw"][idx] <= CAP * peak_orig[idx] * 1.02)),
                        "motion_change": float(drift[idx].mean()),
                        "cadence_change": float(np.nanmean(np.abs(f["cadence_spm"][idx] - f_ref["cadence_spm"][idx]))),
                        "mean_vertical_bw": float(np.mean(f["mean_vertical_bw"][idx])),
                        "mean_vertical_bw_ref": float(np.mean(f_ref["mean_vertical_bw"][idx])),
                        "newton": float(np.mean(f["newton"][idx])), "newton_ref": float(np.mean(f_ref["newton"][idx])),
                        "no_gait": int(np.isnan(f["step_time_s"][idx]).sum())}
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", required=True, choices=("speed", "force"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=160)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = gd.GaitDiffusion(a.gd_root, device=dev)
    windows, clips, heights = smoke.wang(a.features)
    meas, _ = smoke.measured_table(windows, clips, heights)
    path = os.path.join(a.out, f"{a.task}_s{a.seed}{'_dry' if a.dry else ''}.jsonl")
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["arm"] for l in open(path) if l.strip()}
    todo = [x for x in arms(a.dry) if f"{x[0]}|x{x[2]:g}" not in done]
    print(f"device {dev}; task {a.task}; seed {a.seed}; {len(done)} arms done, {len(todo)} to run", flush=True)

    if a.task == "speed":
        rows, x_raw = build_speed(model, windows, heights, meas, 2, a.dry)
        value, mask, thd, weight = anchor_parts(model, x_raw, [r[0] for r in rows])
        n = len(rows)
        print(f"speed task: {n} clips, {len(set(r[0] for r in rows))} base->target pairs", flush=True)
        for name, steps, sc in todo:
            t0 = time.time()

            def fn(i, j, g):
                guide = gd.anchor_guide(value[i:j], thd[i:j], weight)
                return model.sample(value=value[i:j], mask=mask[i:j], guide=guide, guide_steps=steps, guide_lr=BASE_LR * sc,
                                    n_guided=N_ITER, generator=g)
            out = run_chunks(model, a.seed, n, a.chunk, fn)
            pairs, summ = score_speed(model, rows, out, value, heights, meas)
            rec = {"task": "speed", "arm": f"{name}|x{sc:g}", "window": name, "steps": list(steps), "scale": sc, "seed": a.seed,
                   "n": n, "seconds": round(time.time() - t0, 1), "summary": summ, "pairs": pairs}
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print(f"  {rec['arm']:12s} walk cadence err {summ['walk_cadence_spm_mae']:5.1f} (kept-from-base {summ['walk_locked_cadence_mae']:.1f})  "
                  f"run {summ['run_cadence_spm_mae']:5.1f}  change from base {summ['walk_drift']:.2f}  force-motion {summ['walk_newton']:.2f}  "
                  f"no gait {summ['no_gait']}  {rec['seconds']} s", flush=True)
    else:
        rows, x_raw = build_force(model, windows, 2, a.dry)
        value, mask, thd, weight = anchor_parts(model, x_raw, [r[0] for r in rows])
        cap_fn, peak_orig = force_cap_guide(model, x_raw)
        n = len(rows)
        print(f"force task: {n} clips; mean peak of the clips {peak_orig.mean():.2f} body weights", flush=True)

        def run(steps, sc):
            def fn(i, j, g):
                anchor = gd.anchor_guide(value[i:j], thd[i:j], weight)
                gs = [{"fn": anchor, "steps": BLOCKS["10-24"], "lr": BASE_LR, "n": N_ITER}]
                if steps:                                         # at a shared step: the anchor first, then the cap
                    capc, _ = force_cap_guide(model, x_raw[i:j])
                    gs.append({"fn": capc, "steps": steps, "lr": BASE_LR * sc, "n": N_ITER})
                return model.sample(value=value[i:j], mask=mask[i:j], guides=gs, generator=g)
            return run_chunks(model, a.seed, n, a.chunk, fn)

        ref_path = os.path.join(a.out, f"force_ref_s{a.seed}{'_dry' if a.dry else ''}.pt")
        if os.path.exists(ref_path):
            ref = torch.load(ref_path)
        else:
            ref = run((), 0.0)
            torch.save(ref, ref_path)
        f_ref = force_feats(model, ref, rows, heights)
        print(f"reference (no cap): peak {f_ref['peak_vgrf_bw'].mean():.2f} BW, mean vertical force {f_ref['mean_vertical_bw'].mean():.3f} BW, "
              f"force-motion {f_ref['newton'].mean():.2f}; original clips' peak {peak_orig.mean():.2f}", flush=True)
        for name, steps, sc in todo:
            t0 = time.time()
            out = ref if not steps else run(steps, sc)
            rec = {"task": "force", "arm": f"{name}|x{sc:g}", "window": name, "steps": list(steps), "scale": sc, "seed": a.seed,
                   "n": n, "seconds": round(time.time() - t0, 1), "summary": score_force(model, rows, out, ref, f_ref, peak_orig, heights)}
            with open(path, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            s = rec["summary"]
            print(f"  {rec['arm']:12s} " + "  ".join(
                f"{act}: hit {s[act]['target_hit']:5.2f} motion {s[act]['motion_change']:.2f} cadence {s[act]['cadence_change']:.1f} "
                f"meanF {s[act]['mean_vertical_bw']:.3f} f-m {s[act]['newton']:.2f}" for act in s) + f"  {rec['seconds']} s", flush=True)
    print("SWEEP_OK", path, flush=True)


if __name__ == "__main__":
    main()
