"""Stage 3 on the gait model: remove the cadence lock of the speed task.

Stage 1 showed that speed and cadence are fixed in the first two sampling steps. The paper imposes the new speed by
overwriting three pelvis-velocity channels after every step (inpainting), which the model does not carry over to the
legs, and holds the motion to the base clip frame by frame, which pins the timing. This script tests two changes and
where in the chain they must act:

  speed by gradient   a gradient step on the distance between the model's own clean estimate of the pelvis velocity
                      and the target ("both" = on top of the inpainting, "grad" = instead of it). Unlike overwriting,
                      it moves every channel of the half-finished sample, through the network.
  style anchor        holds each motion channel's time-average and amplitude to the base clip, not its frame-by-frame
                      values, so the timing stays free ("frame" = the paper's frame-by-frame anchor).

Every arm stores, per person and base->target pair, the gait features of the regenerated clips, to be scored against
the same person's measured clips at the target speed (motion/report3.py: tuning and held-out people, and two
non-generative baselines). All arms of a seed share the same noise. Resumable (one jsonl line per arm).

Run:  python -I motion/stage3_speed.py --gd-root <clone> --features <gd_features/v1> --out <dir> --seed 0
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

FEATS = ("speed", "cadence_spm", "stride_length", "peak_vgrf_bw", "knee_rom_deg", "stance_frac", "trunk_sway_deg",
         "loading_rate_bw_s", "flight_frac", "mean_vgrf_bw")
WIN = {"0-1": range(0, 2), "0-2": range(0, 3), "0-4": range(0, 5), "0-9": range(0, 10), "2-9": range(2, 10),
       "5-9": range(5, 10), "10-14": range(10, 15), "15-19": range(15, 20), "10-24": range(10, 25), "0-49": range(0, 50)}
SPEED_C = 0.25                                                    # scale of the speed loss (see speed_guide)


def arms(dry=False):
    """name -> dict(speed = 'inpaint' | 'both' | 'grad', sg = (window, strength) | None,
                    anchor = (kind, window, strength) | None)."""
    out = {"paper": dict(speed="inpaint", sg=None, anchor=("frame", "0-49", 1.0)),
           "frame 5-9": dict(speed="inpaint", sg=None, anchor=("frame", "5-9", 1.0)),
           "no anchor": dict(speed="inpaint", sg=None, anchor=None)}
    for mode, scales in (("both", (1.0, 4.0, 16.0, 64.0)), ("grad", (0.25, 1.0, 4.0, 16.0))):
        for w in ("0-1", "0-2", "0-4", "0-9", "2-9", "5-9", "10-24", "0-49"):
            for sc in scales:
                out[f"{mode} {w} x{sc:g}"] = dict(speed=mode, sg=(w, sc), anchor=None)
    anchors = [("frame", "5-9", 1.0), ("frame", "10-14", 4.0), ("frame", "15-19", 4.0), ("style", "5-9", 1.0),
               ("style", "5-9", 4.0), ("style", "10-24", 1.0), ("style", "10-24", 4.0)]
    for mode, w, sc in (("both", "0-4", 4.0), ("both", "0-9", 4.0), ("both", "0-4", 16.0), ("grad", "0-4", 4.0), ("grad", "0-9", 4.0)):
        for a in anchors:
            out[f"{mode} {w} x{sc:g} + {a[0]} {a[1]} x{a[2]:g}"] = dict(speed=mode, sg=(w, sc), anchor=a)
    for a in anchors[3:]:
        out[f"inpaint + {a[0]} {a[1]} x{a[2]:g}"] = dict(speed="inpaint", sg=None, anchor=a)
    if dry:
        keep = ("paper", "both 0-4 x4", "grad 0-9 x4 + style 5-9 x1")
        out = {k: out[k] for k in keep}
    return out


def speed_guide(value):
    """Squared distance between the clean estimate's pelvis velocity and the target, per sample."""
    tgt = value[..., gd.PELVIS_VEL_COLS]

    def f(x0):
        return SPEED_C * ((x0[..., gd.PELVIS_VEL_COLS] - tgt) ** 2).sum(dim=(1, 2))
    return f


def style_guide(value, thd):
    """Timing-free anchor: per motion channel, the time-average and the amplitude (standard deviation over time) of the
    clean estimate are held to the base clip's, with a dead band of 5 % of the channel's range."""
    ref = value[..., s2.FOLLOW]
    m_ref, s_ref = ref.mean(1), ref.std(1)
    tau = thd[:, 0, s2.FOLLOW] / 6.0

    def f(x0):
        v = x0[..., s2.FOLLOW]
        return gd.WINDOW * (torch.relu((v.mean(1) - m_ref).abs() - tau) ** 2 + torch.relu((v.std(1) - s_ref).abs() - tau) ** 2).sum(-1)
    return f


def measured_feats(windows, clips, heights):
    """{act|tag: {person: {feature: value}}}: clip-level speed, cadence and stride length; window means otherwise."""
    meas, _ = smoke.measured_table(windows, clips, heights)
    out = {}
    for key, rows in meas.items():
        out[f"{key[0]}|{key[1]}"] = {}
        for p, r in rows.items():
            f = gd.features(np.stack(windows[key][p]), heights[p])
            rec = {k: float(np.nanmean(f[k])) for k in FEATS}
            rec.update(speed=r["speed"], cadence_spm=r["cadence_spm"], stride_length=r["stride_length"])
            out[f"{key[0]}|{key[1]}"][p] = rec
    return meas, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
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
    meas, mfeats = measured_feats(windows, clips, heights)
    json.dump(mfeats, open(os.path.join(a.out, "measured.json"), "w"))
    rows, x_raw = s2.build_speed(model, windows, heights, meas, 2, a.dry)
    value, mask, thd, weight = s2.anchor_parts(model, x_raw, [r[0] for r in rows])
    n = len(rows)
    h = np.array([heights[r[1]] for r in rows])
    path = os.path.join(a.out, f"speed3_s{a.seed}{'_dry' if a.dry else ''}.jsonl")
    done = {json.loads(l)["arm"] for l in open(path) if l.strip()} if os.path.exists(path) else set()
    todo = {k: v for k, v in arms(a.dry).items() if k not in done}
    print(f"device {dev}; seed {a.seed}; {n} clips; {len(done)} arms done, {len(todo)} to run", flush=True)

    for name, spec in todo.items():
        t0 = time.time()

        def fn(i, j, g):
            gs = []
            if spec["sg"]:
                gs.append({"fn": speed_guide(value[i:j]), "steps": WIN[spec["sg"][0]], "lr": s2.BASE_LR * spec["sg"][1], "n": s2.N_ITER})
            if spec["anchor"]:
                kind, w, sc = spec["anchor"]
                afn = gd.anchor_guide(value[i:j], thd[i:j], weight) if kind == "frame" else style_guide(value[i:j], thd[i:j])
                gs.append({"fn": afn, "steps": WIN[w], "lr": s2.BASE_LR * sc, "n": s2.N_ITER})
            return model.sample(value=value[i:j], mask=None if spec["speed"] == "grad" else mask[i:j], guides=gs, generator=g)
        out = s2.run_chunks(model, a.seed, n, a.chunk, fn)
        win = model.unnormalize(out.to(model.device)).cpu().numpy()
        f = gd.features(win, h)
        f["newton"] = gd.newton_residual(win, h)
        ref = value.cpu()[..., s2.FOLLOW]
        v = out[..., s2.FOLLOW]
        f["frame_dist"] = (v - ref).abs().mean(dim=(1, 2)).numpy()
        f["style_dist"] = (0.5 * ((v.mean(1) - ref.mean(1)).abs() + (v.std(1) - ref.std(1)).abs())).mean(-1).numpy()
        people, cad_err = {}, {"walk": [], "run": []}
        for pair in sorted(set(r[0] for r in rows)):
            idx = [i for i, r in enumerate(rows) if r[0] == pair]
            act, b, t = pair
            rec = {}
            for p in sorted(set(rows[i][1] for i in idx)):
                ii = [i for i in idx if rows[i][1] == p]
                with np.errstate(all="ignore"):
                    rec[p] = {k: float(np.nanmean(f[k][ii])) for k in FEATS + ("newton", "frame_dist", "style_dist")}
                rec[p]["no_gait"] = int(np.isnan(f["step_time_s"][ii]).sum())
                cad_err[act].append(abs(rec[p]["cadence_spm"] - mfeats[f"{act}|{t}"][p]["cadence_spm"]))
            people[f"{act}:{b}->{t}"] = rec
        summ = {"walk_cadence_mae": float(np.nanmean(cad_err["walk"])) if cad_err["walk"] else float("nan"),
                "run_cadence_mae": float(np.nanmean(cad_err["run"])) if cad_err["run"] else float("nan"),
                "no_gait": int(np.isnan(f["step_time_s"]).sum()), "newton": float(np.mean(f["newton"])),
                "frame_dist": float(np.mean(f["frame_dist"])), "style_dist": float(np.mean(f["style_dist"])),
                "speed_err": float(np.mean(np.abs(f["speed"] - np.array([mfeats[f"{r[0][0]}|{r[0][2]}"][r[1]]["speed"] for r in rows]))))}
        with open(path, "a") as fh:
            fh.write(json.dumps({"arm": name, "spec": spec, "seed": a.seed, "n": n, "seconds": round(time.time() - t0, 1),
                                 "summary": summ, "people": people}) + "\n")
        print(f"  {name:38s} cadence err walk {summ['walk_cadence_mae']:5.1f} run {summ['run_cadence_mae']:5.1f}  speed err {summ['speed_err']:.2f}  "
              f"style {summ['style_dist']:.2f} frame {summ['frame_dist']:.2f}  force-motion {summ['newton']:.2f}  no gait {summ['no_gait']}  "
              f"{time.time() - t0:.0f} s", flush=True)
    print("STAGE3_OK", path, flush=True)


if __name__ == "__main__":
    main()
