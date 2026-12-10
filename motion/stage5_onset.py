"""Stage 5 on the gait model: where does a force cap start to work, without the parts of the stage 2 set-up that
could distort the answer?

Stage 2 found that the peak-force cap goes the wrong way at early steps and that the step where it turns right-signed
moves with the push strength (step 3 at x1, step 12 at x64), although peak force is already 77 % fixed at step 1.
Three features of that set-up could be responsible, so they are removed here:

  no anchor, no fixed channels   the model samples freely from pure noise; the only intervention is the cap at one
                                 step. The reference is the same noise without the cap; cap = 85 % of the
                                 reference sample's own peak. (Stage 2 had an anchor acting at steps 10-24 after
                                 every early push, and the pelvis velocity overwritten after every step.)
  one push or five               the cap is applied as 5 gradient iterations at the step (stage 2) or as 1.
  a finer grid of early steps    besides the standard 50 steps, a 100-step grid with 50 steps between noise
                                 levels 999 and 901, where the standard grid has three.

For both grids the script also measures when peak force and the force channels are fixed in the unsteered model
(fresh noise injected into the running chain, as in stage 1), so the onset of the cap can be read against it on the
same grid. Scores: hit in the force channels, and hit backed by the motion (motion fixed, forces regenerated).

Run:  python -I motion/stage5_onset.py --gd-root <clone> --exp14 scripts/exp14 --out <dir> --seed 0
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
import stage1_windows as s1
import stage2_sweep as s2

STD_STEPS = (0, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20, 25, 30, 40, 49)
FINE_STEPS = (0, 1, 2, 4, 6, 10, 15, 20, 30, 40, 49, 52, 55, 60, 70, 85, 99)
SCALES = (1.0, 4.0, 16.0, 64.0)
# The speed loss is one squared scalar per sample, the force loss a hinge summed over 150 frames, so the same
# learning rate is far hotter on speed: at x4 a single push already overshoots the asked change threefold, and five
# pushes oscillate into negative hits. Calibrated on the 12-sample dry run so that x1 lands near a full hit.
SPEED_SCALES = (0.25, 1.0, 4.0, 16.0)
FINE_TIMES = [999 - 2 * i for i in range(50)] + [int(round(v)) for v in np.linspace(899, -1, 51)]
DEC_FEATS = ("peak_vgrf_bw", "forces", "loading_rate_bw_s", "fast", "speed", "whole")
SPEED_REL, SPEED_C = 0.15, float(gd.WINDOW)


def speed_target_guide(model, x_raw: torch.Tensor):
    """Loss = (time-mean pelvis forward velocity - target)^2; target = (1 + SPEED_REL) x the sample's own speed.

    The feature is a time average, so it is LINEAR in the clean estimate and the one-step gradient of a quadratic
    loss on it is unbiased at every noise level. The force cap's feature is a maximum under a hinge and is not.
    Running both targets through this same free-sampling harness is what isolates that difference."""
    ix = gd.IDX["pelvis_tx"]
    assert ix in model.norm_cols, "pelvis_tx is not normalised; the target conversion below would be wrong"
    own = x_raw[..., ix].mean(1).to(model.device)
    sc, mn = torch.zeros(63, device=model.device), torch.zeros(63, device=model.device)
    sc[model.norm_cols], mn[model.norm_cols] = model.scale, model.min
    tgt = own * (1.0 + SPEED_REL) * sc[ix] + mn[ix]

    def f(x0):
        return SPEED_C * (x0[..., ix].mean(1) - tgt) ** 2
    return f, own.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--exp14", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task", choices=("force", "speed"), default="force")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sys.path.insert(0, a.exp14)
    import windows as W
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = gd.GaitDiffusion(a.gd_root, device=dev)
    grids = {"standard": (base, STD_STEPS), "fine": (base.with_times(FINE_TIMES), FINE_STEPS)}
    B, Bw, C, NF, chunk = (12, 6, 2, 24, 64) if a.dry else (256, 128, 6, 1024, 256)
    full_scales = SCALES if a.task == "force" else SPEED_SCALES
    scales = full_scales[1:3] if a.dry else full_scales
    rng = np.random.default_rng(a.seed)
    # The "backed" score regenerates the steered feature's own channels from the rest of the window: for the force
    # cap the motion is given and the forces are refilled, for the speed target everything but the pelvis velocity
    # is given and the velocity is refilled. A cosmetic edit of those channels alone scores near zero either way.
    if a.task == "force":
        kin_mask = torch.zeros((1, gd.WINDOW, 63))
        kin_mask[..., gd.KINEMATIC_COLS] = 1.0
        kin = [i for i in gd.KINEMATIC_COLS if i not in gd.VEL_OR_FORCE_COLS]
    else:
        kin_mask = torch.ones((1, gd.WINDOW, 63))
        kin_mask[..., gd.PELVIS_VEL_COLS] = 0.0
        kin = [i for i in gd.KINEMATIC_COLS if i not in gd.VEL_OR_FORCE_COLS and i not in gd.PELVIS_VEL_COLS]
    tag = "" if a.task == "force" else f"_{a.task}"
    path = os.path.join(a.out, f"onset{tag}_s{a.seed}{'_dry' if a.dry else ''}.json")
    res = {"seed": a.seed, "task": a.task, "grids": {}}

    def target_feat(x_norm):
        """The steered feature in raw units: peak vertical force in body weights, or mean forward speed."""
        w = base.unnormalize(x_norm.to(dev)).cpu().numpy()
        if a.task == "force":
            return np.maximum(w[:, :, gd.IDX["calcn_r_force_vy"]].max(1), w[:, :, gd.IDX["calcn_l_force_vy"]].max(1)) / gd.G
        return w[:, :, gd.IDX["pelvis_tx"]].mean(1)

    for gname, (model, steps) in grids.items():
        steps = steps[:3] + steps[-1:] if a.dry else steps
        t0 = time.time()
        rec = {"times": list(model.times), "steps": list(steps), "t_at_step": [model.times[k] for k in steps]}
        # ---- when are the force features fixed on this grid (unsteered model)
        g = torch.Generator().manual_seed(a.seed + 11)
        fresh = s1.chunked(lambda i, j: model.sample(j - i, generator=g).cpu(), NF, chunk)
        tv = {k: s1.tvar(v) for k, v in s1.all_feats(model, fresh).items()}
        ks = tuple(k for k in ((0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20) if gname == "standard" else
                               (0, 1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40, 49, 52, 55, 60)) if not a.dry or k < 3)
        _, wv = s1.plan_form(model, Bw, C, ks, a.seed, chunk, gname)
        rec["decided"] = {"ks": list(ks), "t": [model.times[k] for k in ks],
                          **{n: s1.decided_stats(ks, (wv[n], tv[n]), W, rng)["decided"] for n in DEC_FEATS}}
        print(f"[{gname}] fixed fraction, peak force: " + "  ".join(f"step {k} (t={model.times[k]}): {d:.2f}"
              for k, d in zip(ks, rec["decided"]["peak_vgrf_bw"])), flush=True)

        # ---- reference chains and the cap
        gx = torch.Generator().manual_seed(1_000_003 * a.seed + 5)
        x_T = torch.randn((B, gd.WINDOW, 63), generator=gx)
        ref = s1.chunked(lambda i, j: model.sample(x_T=x_T[i:j]).cpu(), B, chunk)
        f_ref = gd.features(base.unnormalize(ref.to(dev)).cpu().numpy())
        gait = np.isfinite(f_ref["step_time_s"]) & (f_ref["peak_vgrf_bw"] > 0.9) & (np.abs(f_ref["mean_vgrf_bw"] - 1.0) < 0.2)
        run_like = f_ref["flight_frac"] > 0.03
        ref_raw = base.unnormalize(ref.to(dev)).cpu()
        p_ref = target_feat(ref)
        if a.task == "speed":
            gait = gait & (p_ref > 0.3)      # a relative speed target says nothing on a near-stationary sample

        def implied(x, seed_off):
            gi = torch.Generator().manual_seed(77 * a.seed + seed_off)
            return s1.chunked(lambda i, j: model.sample(value=x[i:j], mask=kin_mask.expand(j - i, -1, -1), generator=gi).cpu(), len(x), chunk)
        p_ref_imp = target_feat(implied(ref, 1))
        rec["n"] = int(B)
        rec["n_gait"] = int(gait.sum())
        rec["n_run_like"] = int((gait & run_like).sum())
        rec["ref_feat"] = float(p_ref[gait].mean())
        rec["implied_noise_floor"] = float(np.abs(p_ref_imp - p_ref)[gait].mean())
        if a.task == "force":                # keys the earlier force reports already read
            rec["ref_peak_bw"], rec["implied_noise_floor_bw"] = rec["ref_feat"], rec["implied_noise_floor"]
        unit = "BW" if a.task == "force" else "m/s"
        print(f"[{gname}] {rec['n_gait']} of {B} reference samples are gait ({rec['n_run_like']} run-like); mean "
              f"{a.task} {rec['ref_feat']:.2f} {unit}; regenerated-channel floor {rec['implied_noise_floor']:.3f} {unit}", flush=True)
        asked = ((1.0 - s2.CAP) if a.task == "force" else SPEED_REL) * p_ref
        sgn = -1.0 if a.task == "force" else 1.0        # the cap lowers the peak, the speed target raises the speed
        arms = []
        for n_iter in (5, 1):
            for sc in scales:
                for k in steps:
                    def fn(i, j):
                        build = s2.force_cap_guide if a.task == "force" else speed_target_guide
                        g, _ = build(model, ref_raw[i:j])
                        return model.sample(x_T=x_T[i:j], guides=[{"fn": g, "steps": (k,), "lr": s2.BASE_LR * sc, "n": n_iter}]).cpu()
                    out = s1.chunked(fn, B, chunk)
                    p_out, p_imp = target_feat(out), target_feat(implied(out, 1))
                    hit = sgn * (p_out - p_ref) / asked
                    ihit = sgn * (p_imp - p_ref_imp) / asked
                    motion = (out - ref)[..., kin].abs().mean(dim=(1, 2)).numpy()
                    f_out = gd.features(base.unnormalize(out.to(dev)).cpu().numpy())
                    row = {"n_iter": n_iter, "scale": sc, "step": int(k), "t": int(model.times[k]),
                           "hit": float(hit[gait].mean()), "implied_hit": float(ihit[gait].mean()),
                           "hit_se": float(hit[gait].std() / np.sqrt(max(gait.sum(), 1))),
                           "motion_change": float(motion[gait].mean()),
                           "still_gait": float(np.isfinite(f_out["step_time_s"][gait]).mean()),
                           "hit_walk": float(hit[gait & ~run_like].mean()) if (gait & ~run_like).any() else None,
                           "hit_run": float(hit[gait & run_like].mean()) if (gait & run_like).any() else None}
                    arms.append(row)
                print(f"[{gname}] {n_iter} push(es) x{sc:g}: hit by step  " + "  ".join(f"{r['step']}:{r['hit']:+.2f}" for r in arms[-len(steps):])
                      + f"  ({time.time() - t0:.0f} s)", flush=True)
                print(f"[{gname}] {n_iter} push(es) x{sc:g}: backed by the motion  " + "  ".join(f"{r['step']}:{r['implied_hit']:+.2f}" for r in arms[-len(steps):]), flush=True)
        rec["arms"] = arms
        res["grids"][gname] = rec
        json.dump(res, open(path, "w"), indent=1)
    print("ONSET_OK", path, flush=True)


if __name__ == "__main__":
    main()
