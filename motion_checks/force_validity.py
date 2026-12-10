"""Is the late force cap on the gait model a real change of gait, or an edit of the force channels only?

The force-cap sweep (motion/stage2_sweep.py, task "force") found that a cap acting only at late sampling steps
reaches almost the whole asked reduction of the peak vertical force while the motion barely changes. A lower peak
force with the same motion is suspicious. This check asks the frozen model what force belongs to the steered
motion: the steered windows are generated again (same seeds, same pipeline, imported from motion/ unchanged), then
ALL motion channels are fixed and the model regenerates the force channels (the model's own force estimate, which
matches measured forces with r = 0.997 on real clips).

Per arm and activity:
  hit            share of the asked reduction in the steered force channels (the sweep's number)
  implied_hit    the same share, scored on the force the model assigns to the steered motion
  gap_bw         RMS difference between the steered vertical force and the implied one, in body weights
                 (reference: the same gap for the uncapped run)
  motion_change  mean absolute change of the motion channels against the uncapped run (normalised units)

Run:  python -I motion_checks/force_validity.py --gd-root <clone> --features <gd_features/v1> --out <dir> --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "motion"))      # read-only use of the gait session's code

import numpy as np
import torch

import gd
import smoke
import stage2_sweep as S

ARMS = [("25-49", 1.0), ("25-49", 4.0), ("0-49", 1.0), ("0-49", 4.0), ("10-24", 4.0), ("0-24", 4.0), ("5-24", 4.0),
        ("k49", 16.0), ("k49", 64.0), ("k40", 64.0), ("k20", 64.0), ("k15", 64.0), ("k12", 64.0)]
VF = [gd.IDX["calcn_r_force_vy"], gd.IDX["calcn_l_force_vy"]]


def steps_of(name: str):
    return (int(name[1:]),) if name.startswith("k") else tuple(S.BLOCKS[name])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--chunk", type=int, default=160)       # must stay 160: the sweep's noise is seeded per chunk
    ap.add_argument("--ref-dir", default="/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243/runs/mjammot/motion/night1209/stage2",
                    help="the sweep's stored uncapped outputs force_ref_s<seed>.pt, used to verify this rebuild")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = gd.GaitDiffusion(a.gd_root, device=dev)
    windows, clips, heights = smoke.wang(a.features)
    rows, x_raw = S.build_force(model, windows, 2, a.dry)
    value, mask, thd, weight = S.anchor_parts(model, x_raw, [r[0] for r in rows])
    _, peak_orig = S.force_cap_guide(model, x_raw)
    n = len(rows)
    asked = (1.0 - S.CAP) * peak_orig
    kin_mask = torch.zeros(1, gd.WINDOW, 63)
    kin_mask[..., gd.KINEMATIC_COLS] = 1.0
    kin = [i for i in gd.KINEMATIC_COLS if i not in gd.VEL_OR_FORCE_COLS]
    acts = np.array([r[0][0] for r in rows])
    arms = ARMS[:2] if a.dry else ARMS
    print(f"device {dev}; {n} clips; arms {arms}; seeds {a.seeds}", flush=True)

    def steered(seed, steps, sc):                                   # the sweep's own pipeline, unchanged
        def fn(i, j, g):
            anchor = gd.anchor_guide(value[i:j], thd[i:j], weight)
            gs = [{"fn": anchor, "steps": S.BLOCKS["10-24"], "lr": S.BASE_LR, "n": S.N_ITER}]
            if steps:
                capc, _ = S.force_cap_guide(model, x_raw[i:j])
                gs.append({"fn": capc, "steps": steps, "lr": S.BASE_LR * sc, "n": S.N_ITER})
            return model.sample(value=value[i:j], mask=mask[i:j], guides=gs, generator=g)
        return S.run_chunks(model, seed, n, a.chunk, fn)

    def implied(seed, out_norm):                                    # motion fixed, forces regenerated; same noise per arm
        def fn(i, j, g):
            v = out_norm[i:j].to(model.device)
            return model.sample(value=v, mask=kin_mask.expand(j - i, -1, -1), generator=g)
        return S.run_chunks(model, seed + 7919, n, a.chunk, fn)

    def vforce(norm):                                               # (n, 150, 2) vertical force in body weights
        return model.unnormalize(norm.to(model.device)).cpu().numpy()[:, :, VF] / gd.G

    # sanity: the model's force for the ORIGINAL clips' motion against the measured force
    f_meas = x_raw.numpy()[:, :, VF] / gd.G
    f_est = vforce(implied(0, model.normalize(x_raw).cpu()))
    sanity = {"rmse_bw": float(np.sqrt(np.mean((f_est - f_meas) ** 2))),
              "peak_bias_bw": float(np.mean(f_est.max((1, 2)) - f_meas.max((1, 2)))),
              "peak_r": float(np.corrcoef(f_est.max((1, 2)), f_meas.max((1, 2)))[0, 1])}
    print(f"real clips: implied vs measured force RMSE {sanity['rmse_bw']:.3f} BW, peak bias {sanity['peak_bias_bw']:+.3f}, "
          f"peak r {sanity['peak_r']:.3f}", flush=True)

    per = {}                                                        # (arm, act) -> lists over seeds
    for seed in a.seeds:
        ref = steered(seed, (), 0.0)
        rp = os.path.join(a.ref_dir, f"force_ref_s{seed}.pt")
        if os.path.exists(rp) and not a.dry:                       # same windows as the sweep? (rounding only, TF32)
            stored = torch.load(rp, map_location="cpu")
            d = (ref - stored).abs()
            print(f"  seed {seed}: rebuild vs the sweep's stored uncapped run: mean abs diff {float(d.mean()):.2e}, "
                  f"max {float(d.max()):.2e} (normalised units, range about +-10)", flush=True)
        f_ref, fi_ref = vforce(ref), vforce(implied(seed, ref))
        pk_ref, pki_ref = f_ref.max((1, 2)), fi_ref.max((1, 2))
        gap_ref = np.sqrt(np.mean((f_ref - fi_ref) ** 2, axis=(1, 2)))
        for name, sc in [("none", 0.0)] + arms:
            t0 = time.time()
            out = ref if name == "none" else steered(seed, steps_of(name), sc)
            f, fi = vforce(out), vforce(implied(seed, out))
            hit = (pk_ref - f.max((1, 2))) / asked
            ihit = (pki_ref - fi.max((1, 2))) / asked
            gap = np.sqrt(np.mean((f - fi) ** 2, axis=(1, 2)))
            mot = (out - ref)[..., kin].abs().mean(dim=(1, 2)).numpy()
            for act in ("walk", "run"):
                m = acts == act
                if m.any():
                    per.setdefault((f"{name}|x{sc:g}", act), []).append(
                        {"seed": seed, "n": int(m.sum()), "hit": float(hit[m].mean()), "implied_hit": float(ihit[m].mean()),
                         "gap_bw": float(gap[m].mean()), "gap_bw_ref": float(gap_ref[m].mean()),
                         "motion_change": float(mot[m].mean()), "peak_bw": float(f.max((1, 2))[m].mean()),
                         "implied_peak_bw": float(fi.max((1, 2))[m].mean())})
            w = per[(f"{name}|x{sc:g}", "walk")][-1]
            print(f"  seed {seed} {name + '|x%g' % sc:11s} walk: hit {w['hit']:5.2f}  implied hit {w['implied_hit']:5.2f}  "
                  f"gap {w['gap_bw']:.3f} BW (uncapped {w['gap_bw_ref']:.3f})  motion change {w['motion_change']:.2f}  "
                  f"{time.time() - t0:.0f} s", flush=True)
    table = []
    for (arm, act), recs in per.items():
        row = {"arm": arm, "activity": act, "seeds": len(recs)}
        for k in ("hit", "implied_hit", "gap_bw", "gap_bw_ref", "motion_change", "peak_bw", "implied_peak_bw"):
            v = np.array([r[k] for r in recs])
            row[k], row[k + "_sd"] = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")
        table.append(row)
    payload = {"sanity_real_clips": sanity, "rows": table, "per_seed": {f"{k[0]}|{k[1]}": v for k, v in per.items()},
               "definition": __doc__.split("Run:")[0].strip()}
    with open(os.path.join(a.out, "force_validity.json"), "w") as fh:
        json.dump(json.loads(json.dumps(payload).replace("NaN", "null")), fh, indent=1)
    print("\narm          activity  hit   implied  gap(BW)  uncapped gap  motion change")
    for r in table:
        print(f"{r['arm']:12s} {r['activity']:8s} {r['hit']:5.2f}  {r['implied_hit']:5.2f}   {r['gap_bw']:.3f}    "
              f"{r['gap_bw_ref']:.3f}         {r['motion_change']:.2f}")
    print("VALIDITY_OK", flush=True)


if __name__ == "__main__":
    main()
