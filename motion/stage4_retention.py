"""Stage 4 on the gait model: does the model keep a steering edit?

A steered clip and its seed-matched unsteered clip are both re-noised to sampling step r and regenerated freely
(no fixed channels, no anchor, no guidance), with the same regeneration noise. If the edit is something the model
treats as a real property of the sample, the difference between the two clips survives. If it is a surface edit, the
model undoes it. Retention = slope through the origin of (difference after regeneration) on (difference before),
across clips. The same test on natural differences between unsteered clips gives the reference level.

Two edits are tested:
  force   the peak-force cap of stage 2 (same pipeline, seeds and noise, so the steered clips are the stage 2 ones):
          edit = drop of the peak vertical force.
  speed   speed imposed only by a gradient on the clean estimate (stage 3, "grad" arms, no anchor):
          edit = change of the mean forward speed against the unguided sample from the same noise.

Run:  python -I motion/stage4_retention.py --gd-root <clone> --features <gd_features/v1> --out <dir> --seed 0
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
import stage2_sweep as s2
import stage3_speed as s3

LEVELS = (1, 2, 5, 10, 20, 30)
FORCE_ARMS = [("25-49", 4.0), ("k49", 64.0), ("k40", 64.0), ("0-49", 4.0), ("0-49", 1.0), ("10-24", 4.0), ("5-24", 4.0),
              ("k20", 64.0), ("k15", 64.0), ("k12", 64.0)]
SPEED_ARMS = [("0-1", 1.0), ("0-4", 1.0), ("2-9", 1.0), ("5-9", 4.0), ("10-24", 4.0), ("0-49", 1.0)]


def steps_of(name):
    return (int(name[1:]),) if name.startswith("k") else tuple(s2.BLOCKS[name]) if name in s2.BLOCKS else tuple(s3.WIN[name])


def regen(model, x, level, m, seed, chunk):
    """Free regeneration of x (normalised, cpu) from sampling step `level`; noise depends only on (seed, level, m, chunk)."""
    outs = []
    for ci, a in enumerate(range(0, len(x), chunk)):
        g = torch.Generator().manual_seed(9_000_011 * seed + 10_007 * level + 101 * m + ci)
        outs.append(model.sample(x_ref=x[a:a + chunk], start=level, generator=g).cpu())
    return torch.cat(outs)


def slope0(d0, d1):
    ok = np.isfinite(d0) & np.isfinite(d1)
    return float((d0[ok] * d1[ok]).sum() / max((d0[ok] ** 2).sum(), 1e-12))


def retention(model, feat, x_ref, x_arms, seed, chunk, M, levels):
    """feat: normalised cpu tensor -> (N,) numpy. Returns {level: {"natural": slope, arm: slope, ...}} and base edits."""
    f_ref = feat(x_ref)
    f_arm = {k: feat(v) for k, v in x_arms.items()}
    out = {}
    for r in levels:
        t0 = time.time()
        reg_ref = np.mean([feat(regen(model, x_ref, r, m, seed, chunk)) for m in range(M)], 0)
        ok = np.isfinite(f_ref) & np.isfinite(reg_ref)
        row = {"natural": float(np.polyfit(f_ref[ok], reg_ref[ok], 1)[0])}
        for k, x in x_arms.items():
            reg = np.mean([feat(regen(model, x, r, m, seed, chunk)) for m in range(M)], 0)
            row[k] = slope0(f_arm[k] - f_ref, reg - reg_ref)
        out[str(r)] = row
        print(f"    re-noised to step {r:2d}: natural {row['natural']:.2f} | " + "  ".join(f"{k} {v:.2f}" for k, v in row.items() if k != "natural")
              + f"  ({time.time() - t0:.0f} s)", flush=True)
    edits = {k: {"mean_edit": float(np.nanmean(f_arm[k] - f_ref)), "mean_abs_edit": float(np.nanmean(np.abs(f_arm[k] - f_ref)))} for k in x_arms}
    return out, edits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-dir", default="", help="stage 2 output folder with force_ref_s<seed>.pt (to verify the rebuild)")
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
    M, levels = (2, (2, 20)) if a.dry else (4, LEVELS)
    res = {"seed": a.seed, "levels": list(levels), "M": M}

    def peak(x):
        w = model.unnormalize(x.to(model.device)).cpu().numpy()
        return np.maximum(w[:, :, gd.IDX["calcn_r_force_vy"]].max(1), w[:, :, gd.IDX["calcn_l_force_vy"]].max(1)) / gd.G

    def speed(x):
        return model.unnormalize(x.to(model.device)).cpu().numpy()[:, :, gd.IDX["pelvis_tx"]].mean(1)

    # ---------------------------------------------------------------- force cap (stage 2 pipeline, same noise)
    rows, x_raw = s2.build_force(model, windows, 2, a.dry)
    value, mask, thd, weight = s2.anchor_parts(model, x_raw, [r[0] for r in rows])
    n = len(rows)

    def run_force(steps, sc):
        def fn(i, j, g):
            gs = [{"fn": gd.anchor_guide(value[i:j], thd[i:j], weight), "steps": s2.BLOCKS["10-24"], "lr": s2.BASE_LR, "n": s2.N_ITER}]
            if steps:
                gs.append({"fn": s2.force_cap_guide(model, x_raw[i:j])[0], "steps": steps, "lr": s2.BASE_LR * sc, "n": s2.N_ITER})
            return model.sample(value=value[i:j], mask=mask[i:j], guides=gs, generator=g)
        return s2.run_chunks(model, a.seed, n, a.chunk, fn)

    ref = run_force((), 0.0)
    rp = os.path.join(a.ref_dir, f"force_ref_s{a.seed}.pt")
    if a.ref_dir and os.path.exists(rp) and not a.dry:
        res["rebuild_max_abs_diff"] = float((torch.load(rp) - ref).abs().max())
        print(f"force reference rebuilt; max abs difference to the stage 2 file {res['rebuild_max_abs_diff']:.2e}", flush=True)
    arms = FORCE_ARMS[:2] if a.dry else FORCE_ARMS
    x_arms = {}
    for name, sc in arms:
        x_arms[f"{name}|x{sc:g}"] = run_force(steps_of(name), sc)
    act = np.array([r[0][0] for r in rows])
    res["force"] = {}
    for label, sel in (("walk", act == "walk"), ("run", act == "run")):
        if not sel.any():
            continue
        idx = torch.from_numpy(np.where(sel)[0])
        print(f"  force cap, {label} ({int(sel.sum())} clips): share of the peak-force drop kept after re-noising", flush=True)
        ret, edits = retention(model, peak, ref[idx], {k: v[idx] for k, v in x_arms.items()}, a.seed, a.chunk, M, levels)
        res["force"][label] = {"retention": ret, "edits_bw": edits, "n": int(sel.sum())}
    json.dump(res, open(os.path.join(a.out, f"retention_s{a.seed}{'_dry' if a.dry else ''}.json"), "w"), indent=1)

    # ---------------------------------------------------------------- speed by gradient only (stage 3 "grad" arms)
    rows, x_raw = s2.build_speed(model, windows, heights, meas, 2, a.dry)
    keep = list(range(0, len(rows), 1 if a.dry else 3))
    rows, x_raw = [rows[i] for i in keep], x_raw[keep]
    value, mask, thd, weight = s2.anchor_parts(model, x_raw, [r[0] for r in rows])
    n = len(rows)

    def run_speed(steps, sc):
        def fn(i, j, g):
            gs = [{"fn": s3.speed_guide(value[i:j]), "steps": steps, "lr": s2.BASE_LR * sc, "n": s2.N_ITER}] if steps else []
            return model.sample(value=value[i:j], mask=None, guides=gs, generator=g)
        return s2.run_chunks(model, a.seed, n, a.chunk, fn)

    ref = run_speed((), 0.0)
    arms = SPEED_ARMS[:2] if a.dry else SPEED_ARMS
    x_arms = {f"{name}|x{sc:g}": run_speed(steps_of(name), sc) for name, sc in arms}
    tgt = speed(value.cpu())
    reached = {k: slope0(tgt - speed(ref), speed(v) - speed(ref)) for k, v in x_arms.items()}
    print(f"  speed by gradient ({n} clips): share of the asked speed change reached {json.dumps({k: round(v, 2) for k, v in reached.items()})}", flush=True)
    print("  share of the speed change kept after re-noising", flush=True)
    ret, edits = retention(model, speed, ref, x_arms, a.seed, a.chunk, M, levels)
    res["speed"] = {"retention": ret, "edits_heights_per_s": edits, "reached": reached, "n": n}
    path = os.path.join(a.out, f"retention_s{a.seed}{'_dry' if a.dry else ''}.json")
    json.dump(res, open(path, "w"), indent=1)
    print("RETENTION_OK", path, flush=True)


if __name__ == "__main__":
    main()
