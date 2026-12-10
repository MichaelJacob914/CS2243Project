"""First test of the public GaitDynamics diffusion model on our data. No training.

  1. Unconditional generation: does the frozen model produce gait windows from pure noise?
  2. Force estimation: fix all kinematics of real clips, let the model generate the forces, compare with the
     measured forces (checks loader, sampler, units and our feature converter in one go).
  3. Speed task (the paper's downstream task 3) on Wang2023, where the same 9 people walk at 6 speeds and run at 3:
     take a person's clip at a base speed, set the forward pelvis velocity to another measured speed, regenerate
     the rest, and compare cadence and stride length with that person's measured clips at the target speed.
     The arms differ ONLY in the sampling steps at which the paper's anchor guidance acts.
  4. Kept fraction: re-noise real windows to sampling step s, regenerate with no constraint, and measure how much
     of each feature survives. A first look at whether different features are fixed at different steps.

Run:  python -I motion/smoke.py --gd-root <GaitDynamics clone> --features <gd_features/v1> --out <dir> [--dry]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I drops the script directory from sys.path

import numpy as np
import torch

import gd

ARMS = {"all steps (paper)": range(0, 50), "no guidance": (), "steps 0-4": range(0, 5), "steps 0-9": range(0, 10),
        "steps 10-24": range(10, 25), "steps 25-49": range(25, 50)}
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated categorical palette, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KEPT_FEATURES = {"mode": "walk or run", "speed": "speed", "cadence_spm": "cadence", "knee_rom_deg": "knee range",
                 "peak_vgrf_bw": "peak vertical force"}
TASKS = {"walk": (36, (18, 27, 45, 54)), "run": (81, (63, 99))}     # base tag, target tags (tag = km/h x 10)
KEPT_STARTS = tuple(range(0, 15)) + (16, 18, 20, 25, 35)


def wang(features_root: str, starts=(50, 250, 450, 650, 850)):
    """Wang2023. windows: {(activity, tag): {subject: [window (150, 63), ...]}} in upstream units;
    clips: same keys, whole clips; heights: {subject: height_m}."""
    windows, clips, heights = {}, {}, {}
    for act in ("walk", "run"):
        for f in sorted(glob.glob(os.path.join(features_root, act, "Wang2023", "*.npz"))):
            m = re.search(r"_(Subj\d+)_(run|walk)_(\d+)_segment", os.path.basename(f))
            if not m:
                continue
            s, meta = gd.load_clip(f)
            if meta.get("bad_cop") or meta.get("bad_lumbar") or meta.get("large_turn") or meta.get("n_breaks", 0):
                continue
            key, sub = (m.group(2), int(m.group(3))), m.group(1)
            heights[sub] = float(meta["height_m"])
            wins = [s[a:a + gd.WINDOW] for a in starts if a + gd.WINDOW <= s.shape[0]]
            windows.setdefault(key, {}).setdefault(sub, []).extend(wins)
            if s.shape[0] >= 400:
                clips.setdefault(key, {}).setdefault(sub, []).append(s)
    return windows, clips, heights


def feats(win, heights=None):
    f = gd.features(win, heights)
    f["mode"] = (f["flight_frac"] > 0.03).astype(float)       # 1 = run-like (both feet off the ground at times)
    return f


def measured_table(windows, clips, heights):
    """Per (activity, tag) and subject: measured features. Cadence comes from the whole ~10 s clips (many strides);
    the same estimator applied to single 1.5 s windows is compared with it to validate the window estimate."""
    out, err = {}, {"walk": [], "run": []}
    for key in sorted(windows):
        rows = {}
        for sub, wins in sorted(windows[key].items()):
            f = feats(np.stack(wins), heights[sub])
            cl = clips.get(key, {}).get(sub, [])
            step = np.array([gd.step_time(c[None])[0] for c in cl]) if cl else np.array([np.nan])
            speed = float(np.mean([c[:, gd.IDX["pelvis_tx"]].mean() for c in cl]) * heights[sub]) if cl else float(np.mean(f["speed"]))
            cad = float(np.nanmean(60.0 / step)) if np.isfinite(step).any() else float("nan")
            rows[sub] = {"speed": speed, "cadence_spm": cad, "stride_length": speed * 120.0 / cad,
                         "peak_vgrf_bw": float(np.mean(f["peak_vgrf_bw"])), "knee_rom_deg": float(np.mean(f["knee_rom_deg"])),
                         "mode": float(np.mean(f["mode"])), "n_windows": len(wins), "n_clips": len(cl)}
            err[key[0]].extend(np.abs(f["cadence_spm"] - cad).tolist())
        out[key] = rows
    val = {a: {"mae_spm": float(np.nanmean(e)), "median_spm": float(np.nanmedian(e)), "no_estimate_frac": float(np.isnan(e).mean()),
               "n_windows": len(e)} for a, e in err.items()}
    return out, val


def unconditional(model, n, gen):
    win = model.unnormalize(model.sample(n, generator=gen)).cpu().numpy()
    f = feats(win)
    pct = lambda v: [float(np.nanpercentile(v, q)) for q in (5, 50, 95)]
    return win, f, {"n": int(n), "run_like": int(f["mode"].sum()), "with_double_support": int((f["double_support_frac"] > 0.05).sum()),
                    "periodic_gait_found": int(np.isfinite(f["step_time_s"]).sum()),
                    "speed_heights_per_s": pct(f["speed"]), "peak_vgrf_bw": pct(f["peak_vgrf_bw"]),
                    "knee_rom_deg": pct(f["knee_rom_deg"]), "cadence_spm": pct(f["cadence_spm"]) if np.isfinite(f["cadence_spm"]).any() else None,
                    "neg_vgrf_frac_mean": float(f["neg_vgrf_frac"].mean())}


def force_estimation(model, windows, gen, per_key=4):
    sel = [(key, sub, ws[0]) for key in sorted(windows) for sub, ws in sorted(windows[key].items())[:per_key]]
    x = torch.from_numpy(np.stack([w for *_, w in sel]))
    value = model.normalize(x)
    mask = torch.zeros_like(value)
    mask[..., gd.KINEMATIC_COLS] = 1.0
    pred = model.unnormalize(model.sample(value=value, mask=mask, generator=gen)).cpu().numpy()
    true = x.numpy()
    rows = []
    for i, (key, sub, _) in enumerate(sel):
        a = np.concatenate([true[i, :, gd.IDX[c]] for c in ("calcn_r_force_vy", "calcn_l_force_vy")]) / gd.G
        b = np.concatenate([pred[i, :, gd.IDX[c]] for c in ("calcn_r_force_vy", "calcn_l_force_vy")]) / gd.G
        rows.append({"activity": key[0], "tag": key[1], "subject": sub, "r": float(np.corrcoef(a, b)[0, 1]),
                     "rmse_bw": float(np.sqrt(np.mean((a - b) ** 2)))})
    v = value.cpu().numpy()
    return rows, {"n_windows": len(rows), "r_mean": float(np.mean([r["r"] for r in rows])),
                  "rmse_bw_mean": float(np.mean([r["rmse_bw"] for r in rows])),
                  "normalised_values_outside_10.5": float((np.abs(v) > 10.5).mean())}   # public normaliser maps to +-10


def speed_task(model, windows, heights, meas, act, seed, arms, n_base=3, limit=None):
    base_tag, targets = TASKS[act]
    subs = sorted(windows[(act, base_tag)])[:limit]
    wins, owner = [], []
    for s in subs:
        for w in windows[(act, base_tag)][s][::2][:n_base]:       # every second window: different stretches
            wins.append(w)
            owner.append(s)
    base_win = torch.from_numpy(np.stack(wins))
    h = np.array([heights[s] for s in owner])
    weight = torch.ones(63)
    weight[gd.VEL_OR_FORCE_COLS] = 0.0
    follow = [i for i in range(63) if i not in gd.VEL_OR_FORCE_COLS and i not in gd.PELVIS_VEL_COLS]
    out = {}
    for tgt in targets:
        keep = [i for i, s in enumerate(owner) if s in meas[(act, tgt)]]
        own = [owner[i] for i in keep]
        people = sorted(set(own))
        ratio = np.array([meas[(act, tgt)][o]["speed"] / meas[(act, base_tag)][o]["speed"] for o in own])
        x = base_win[keep].clone()
        x[..., gd.IDX["pelvis_tx"]] *= torch.from_numpy(ratio).float()[:, None]
        value = model.normalize(x)
        mask = torch.zeros_like(value)
        mask[..., gd.PELVIS_VEL_COLS] = 1.0
        thd = 0.3 * (value.amax(dim=(0, 1)) - value.amin(dim=(0, 1)))     # upstream: 30 % of each channel's range
        guide = gd.anchor_guide(value, thd, weight.to(value.device))
        m_t, m_b = meas[(act, tgt)], meas[(act, base_tag)]
        locked = float(np.mean([abs(m_b[p]["cadence_spm"] - m_t[p]["cadence_spm"]) for p in people]))
        for arm, steps in arms.items():
            t0 = time.time()
            gen = torch.Generator().manual_seed(seed)                    # same noise for every arm
            s = model.sample(value=value, mask=mask, guide=guide, guide_steps=steps, generator=gen)
            f = feats(model.unnormalize(s).cpu().numpy(), h[keep])
            row = {"n_windows": len(keep), "n_people": len(people), "seconds": round(time.time() - t0, 1),
                   "drift_from_base": float((s - value)[..., follow].abs().mean()),     # normalised units
                   "no_gait_found": int(np.isnan(f["step_time_s"]).sum()), "locked_cadence_mae": locked}
            per = {k: {p: float(np.nanmean(f[k][[j for j, o in enumerate(own) if o == p]])) for p in people}
                   for k in ("speed", "cadence_spm", "stride_length", "peak_vgrf_bw", "mode")}
            for k in per:
                row[k] = float(np.nanmean(list(per[k].values())))
                row[f"measured_{k}"] = float(np.mean([m_t[p][k] for p in people]))
            for k in ("cadence_spm", "stride_length", "peak_vgrf_bw"):   # paired with the same people, measured
                d = np.array([per[k][p] - m_t[p][k] for p in people])
                row[f"{k}_mae"], row[f"{k}_bias"] = float(np.nanmean(np.abs(d))), float(np.nanmean(d))
            out[f"{tgt}|{arm}"] = row
            print(f"  {act} {base_tag}->{tgt} | {arm:18s} cadence {row['cadence_spm']:6.1f} (measured {row['measured_cadence_spm']:6.1f}, "
                  f"error {row['cadence_spm_mae']:5.1f}, if kept from base {locked:5.1f})  stride error {row['stride_length_mae']:.2f} m  "
                  f"run-like {row['mode']:.2f} (measured {row['measured_mode']:.2f})  change from base {row['drift_from_base']:.2f}  "
                  f"no gait {row['no_gait_found']}  {row['seconds']} s", flush=True)
    return out


def kept_fraction(model, windows, fresh, seed, starts, n_regen, limit=None):
    """Re-noise real windows to sampling step s and regenerate freely. For a continuous feature, kept =
    1 - (variance across regenerations of one window) / (variance across fresh unconstrained samples).
    For walk-or-run, kept = fraction of regenerations with the base window's gait."""
    wins = [w for act in ("walk", "run") for s in sorted(windows[(act, TASKS[act][0])])[:limit]
            for w in windows[(act, TASKS[act][0])][s][::2][:3]]
    x_ref = model.normalize(torch.from_numpy(np.stack(wins)))
    base_mode = feats(np.stack(wins))["mode"]
    fresh_var = {k: float(np.nanvar(fresh[k])) for k in KEPT_FEATURES if k != "mode"}
    curves = {k: [] for k in KEPT_FEATURES}
    for s in starts:
        reg = {k: [] for k in KEPT_FEATURES}
        for r in range(n_regen):
            gen = torch.Generator().manual_seed(seed + 1000 * r + s)
            f = feats(model.unnormalize(model.sample(x_ref=x_ref, start=s, generator=gen)).cpu().numpy())
            for k in KEPT_FEATURES:
                reg[k].append(f[k])
        for k in KEPT_FEATURES:
            a = np.stack(reg[k])                                  # (n_regen, n_windows)
            if k == "mode":
                curves[k].append(float((a == base_mode[None]).mean()))
            else:
                with np.errstate(all="ignore"):
                    curves[k].append(float(1.0 - np.nanmean(np.nanvar(a, axis=0)) / fresh_var[k]))
        print(f"  re-noised to step {s:2d}: " + "  ".join(f"{KEPT_FEATURES[k]} {curves[k][-1]:.2f}" for k in KEPT_FEATURES), flush=True)
    return {"starts": list(starts), "n_windows": len(wins), "n_regen": n_regen, "run_windows_frac": float(base_mode.mean()),
            "fresh_variance": fresh_var, "kept": curves}


def figure(path, uwin, tasks, kept, arms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "axes.titlesize": 9.5, "axes.titleweight": "bold",
                         "axes.titlelocation": "left"})
    fig, ax = plt.subplots(2, 3, figsize=(14.5, 7.8), dpi=110)
    t = np.arange(gd.WINDOW) / 100.0
    blue = SLOTS[0]

    # unconditional samples: one series, one colour, no legend
    order = np.argsort(uwin[:, :, gd.IDX["pelvis_tx"]].mean(1))
    for i in order[np.linspace(0, len(order) - 1, 6).astype(int)]:
        ax[0, 0].plot(t, np.rad2deg(uwin[i, :, gd.IDX["knee_angle_r"]]), color=blue, lw=1.4, alpha=0.85)
        ax[0, 1].plot(t, uwin[i, :, gd.IDX["calcn_r_force_vy"]] / gd.G, color=blue, lw=1.4, alpha=0.85)
    ax[0, 0].set(title="Generated from pure noise: right knee angle", xlabel="time (s)", ylabel="knee angle (deg)")
    ax[0, 1].set(title="Generated from pure noise: right vertical force", xlabel="time (s)", ylabel="force (body weights)")
    for a in (ax[0, 0], ax[0, 1]):
        a.text(0.99, 0.98, "6 of the samples, slowest to fastest", transform=a.transAxes, ha="right", va="top", color=INK2, fontsize=8)

    # kept fraction per feature against the step the window was re-noised to
    a = ax[0, 2]
    for (k, lab), c in zip(KEPT_FEATURES.items(), SLOTS):
        a.plot(kept["starts"], kept["kept"][k], color=c, lw=2, marker="o", ms=5, mec="white", mew=1, label=lab)
    a.axhline(0.5, color=INK2, lw=0.8, ls=(0, (4, 3)))
    a.set(title="How much of a real clip survives re-noising", ylabel="fraction of the feature kept",
          xlabel="step the clip is re-noised to (0 = pure noise)")
    a.set_ylim(-0.1, 1.05)
    a.legend(frameon=False, fontsize=8, loc="lower right")

    # speed task: cadence error by arm. The arms are categories on the axis, so one hue.
    names = list(arms)
    for col, act in enumerate(("walk", "run")):
        a = ax[1, col]
        vals = [np.mean([tasks[act][f"{tg}|{arm}"]["cadence_spm_mae"] for tg in TASKS[act][1]]) for arm in names]
        locked = np.mean([tasks[act][f"{tg}|{names[0]}"]["locked_cadence_mae"] for tg in TASKS[act][1]])
        y = np.arange(len(names))[::-1]
        a.barh(y, vals, height=0.56, color=blue)
        for yi, v in zip(y, vals):
            a.text(v + 0.01 * max(max(vals), locked), yi, f"{v:.1f}", va="center", ha="left", fontsize=8, color=INK)
        a.axvline(locked, color=INK, lw=1.2, ls=(0, (4, 3)))
        a.text(locked, len(names) - 0.35, " cadence left as in the base clip", fontsize=8, color=INK2, va="bottom",
               ha="left" if locked < 0.6 * max(max(vals), locked) else "right")
        a.set_yticks(y)
        a.set_yticklabels(names)
        a.set_ylim(-0.6, len(names) - 0.1)
        a.grid(axis="y", visible=False)
        a.set(title=f"Speed task, {'walking' if act == 'walk' else 'running'}: cadence error",
              xlabel="error against measured cadence (steps per minute)")
        a.set_xlim(0, 1.18 * max(max(vals), locked))

    # table view with the exact numbers
    a = ax[1, 2]
    a.axis("off")
    rows = []
    for act in ("walk", "run"):
        for arm in names:
            r = [tasks[act][f"{tg}|{arm}"] for tg in TASKS[act][1]]
            rows.append([act, arm, f"{np.mean([x['cadence_spm_mae'] for x in r]):.1f}", f"{np.mean([x['stride_length_mae'] for x in r]):.2f}",
                         f"{np.mean([x['peak_vgrf_bw_mae'] for x in r]):.2f}", f"{np.mean([x['drift_from_base'] for x in r]):.2f}"])
    tb = a.table(cellText=rows, colLabels=["gait", "anchor acts at", "cadence\nerror", "stride\nerror (m)", "peak force\nerror (BW)", "change\nfrom base"],
                 bbox=[0.0, 0.0, 1.0, 0.9], cellLoc="left", edges="horizontal", colWidths=[0.09, 0.27, 0.15, 0.16, 0.18, 0.15])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1.0, 1.5)
    for (r_, c_), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r_ == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_height(cell.get_height() * 1.5)
    a.set_title("Speed task: mean errors", loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true", help="tiny version for a syntax check")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    model = gd.GaitDiffusion(a.gd_root, device=dev)
    print(f"loaded on {dev} in {time.time() - t0:.1f} s; threads {torch.get_num_threads()}", flush=True)
    windows, clips, heights = wang(a.features)
    meas, val = measured_table(windows, clips, heights)
    print("Wang2023 measured (people | speed m/s, cadence spm, stride m, peak force BW, run-like):", flush=True)
    for key, rows in meas.items():
        print(f"  {key[0]:4s} {key[1]:3d}: {len(rows)} | " + "  ".join(
            f"{np.nanmean([r[k] for r in rows.values()]):.2f}" for k in ("speed", "cadence_spm", "stride_length", "peak_vgrf_bw", "mode")), flush=True)
    print("cadence from one 1.5 s window against the whole clip:", json.dumps(val), flush=True)

    lim = 1 if a.dry else None
    gen = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    uwin, ufeat, usum = unconditional(model, 4 if a.dry else 256, gen)
    print(f"[1] unconditional ({time.time() - t0:.1f} s):", json.dumps(usum), flush=True)

    t0 = time.time()
    rows, fsum = force_estimation(model, windows, gen, per_key=1 if a.dry else 4)
    print(f"[2] force estimation ({time.time() - t0:.1f} s):", json.dumps(fsum), flush=True)

    arms = {"all steps (paper)": (0, 49), "no guidance": ()} if a.dry else ARMS
    print("[3] speed task", flush=True)
    tasks = {act: speed_task(model, windows, heights, meas, act, a.seed, arms, limit=lim) for act in ("walk", "run")}

    print("[4] kept fraction", flush=True)
    kept = kept_fraction(model, windows, ufeat, a.seed, starts=(0, 6, 25) if a.dry else KEPT_STARTS, n_regen=2 if a.dry else 8, limit=lim)

    json.dump({"unconditional": usum, "force_estimation": {"summary": fsum, "windows": rows},
               "measured": {f"{k[0]}|{k[1]}": v for k, v in meas.items()}, "cadence_estimator_check": val,
               "speed_task": tasks, "kept_fraction": kept, "arms": {k: list(v) for k, v in arms.items()},
               "seed": a.seed, "dry": a.dry}, open(os.path.join(a.out, "smoke.json"), "w"), indent=1)
    figure(os.path.join(a.out, "smoke.png"), uwin, tasks, kept, arms)
    print("SMOKE_OK", os.path.join(a.out, "smoke.json"), flush=True)


if __name__ == "__main__":
    main()
