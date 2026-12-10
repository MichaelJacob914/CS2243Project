"""Gait force cap at EARLY sampling steps, with the cap's gradient taken through a lookahead.

Background: in the force-cap sweep a cap that acts in the first ten sampling steps moves the peak force the wrong
way, and a late cap only edits the force channels (motion_checks/force_validity.py). The explanation under test:
at an early step the model's clean estimate is an average over many possible gaits, and the cap applied to that
average does not point toward gaits with a lower peak force. Here the cap's loss is evaluated on the clean estimate
reached after n further noise-free sampling steps from the current state (gradient through those steps), and the
step keeps the size of the ordinary gradient step, so only its direction changes. n = 0 is the ordinary cap.

Everything else is the sweep's pipeline (imported from motion/, unchanged): real Wang2023 clips, speed channels
fixed, anchor to the clip at steps 10-24, same seeds. The sampler below is a copy of motion/gd.py's loop with the
lookahead added; with n = 0 it is checked to reproduce the sweep's stored outputs exactly before anything is scored.

Scores per arm (see force_validity.py): hit in the force channels, hit backed by the motion (forces regenerated
from the steered motion), motion change against the uncapped run.

Run:  python -I motion_checks/force_lookahead.py --gd-root <clone> --features <gd_features/v1> --out <dir> --seeds 0 1 2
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

BLOCKS = {"0-4": range(0, 5), "5-9": range(5, 10), "2-9": range(2, 10)}
VF = [gd.IDX["calcn_r_force_vy"], gd.IDX["calcn_l_force_vy"]]


def sample_la(model, value, mask, guides, generator, sub: int = 32):
    """motion/gd.py GaitDiffusion.sample for the case (value, mask, guides), plus per-term lookahead "la".
    A term may carry "slice_fn"(a, b) -> loss function for samples a..b of this chunk (needed for lookahead, whose
    gradient is computed in sub-batches of `sub` to bound memory; the noise draws stay those of the full chunk)."""
    dev = model.device

    def randn(shape):
        return torch.randn(shape, generator=generator, device="cpu").to(dev)

    n = value.shape[0]
    shape = (n, gd.WINDOW, 63)
    x = randn(shape)
    mask, value = mask.to(dev).float(), value.to(dev)
    for i in range(gd.N_SAMPLE_STEPS):
        t, t_next = model.times[i], model.times[i + 1]
        for g in guides:
            if i not in g["steps"]:
                continue
            n_la = min(int(g.get("la", 0)), gd.N_SAMPLE_STEPS - 1 - i)
            for _ in range(g["n"]):
                x = x.detach().requires_grad_(True)
                with torch.enable_grad():
                    x0, _ = model.predict(x, t)
                    loss = g["fn"](x0).sum()
                grad, = torch.autograd.grad(loss, x)
                if n_la > 0:
                    parts = []
                    for a in range(0, n, sub):
                        b = min(a + sub, n)
                        xl = x[a:b].detach().requires_grad_(True)
                        with torch.enable_grad():
                            xx = xl
                            for j in range(i, i + n_la):
                                tn = model.times[j + 1]
                                x0j, epsj = model.predict(xx, model.times[j])
                                xx = x0j * model.ac[tn].sqrt() + (1 - model.ac[tn]).sqrt() * epsj
                                keep = value[a:b] * model.ac[tn].sqrt() + (1 - model.ac[tn]).sqrt() * epsj.detach()
                                xx = keep * mask[a:b] + (1 - mask[a:b]) * xx      # fixed channels stay on their value
                            x0l, _ = model.predict(xx, model.times[i + n_la])
                            lossl = g["slice_fn"](a, b)(x0l).sum()
                        gl, = torch.autograd.grad(lossl, xl)
                        parts.append(gl)
                    gl = torch.cat(parts)
                    grad = gl * (grad.flatten(1).norm(dim=1) / gl.flatten(1).norm(dim=1).clamp_min(1e-20))[:, None, None]
                x = (x - g["lr"] * grad).detach()
        with torch.no_grad():
            x0, eps = model.predict(x, t)
            if t_next < 0:
                x = value * mask + (1 - mask) * x0
                break
            x = x0 * model.ac[t_next].sqrt() + (1 - model.ac[t_next]).sqrt() * eps
            x = model.q_sample(value, t_next, randn(shape)) * mask + (1 - mask) * x
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--chunk", type=int, default=160)       # must stay 160: the sweep's noise is seeded per chunk
    ap.add_argument("--ref-dir", default="/n/netscratch/hankyang_lab/Everyone/mjammot/cs2243/runs/mjammot/motion/night1209/stage2")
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

    arms = []                                                # (name, steps, strength, lookahead)
    for name in ("0-4", "5-9", "2-9"):
        for sc in (1.0, 4.0, 16.0):
            for la in (0, 5, 10, 15, 20):
                arms.append((name, tuple(BLOCKS[name]), sc, la))
    for k in (2, 4, 6, 8):
        for sc in (16.0, 64.0):
            for la in (0, 10, 20):
                arms.append((f"k{k}", (k,), sc, la))
    if a.dry:
        arms = [("0-4", tuple(BLOCKS["0-4"]), 4.0, 0), ("0-4", tuple(BLOCKS["0-4"]), 4.0, 3)]
    print(f"device {dev}; {n} clips; {len(arms)} arms; seeds {a.seeds}", flush=True)

    def steered(seed, steps, sc, la, own_loop=True):
        def fn(i, j, g):
            anchor = gd.anchor_guide(value[i:j], thd[i:j], weight)
            gs = [{"fn": anchor, "steps": set(S.BLOCKS["10-24"]), "lr": S.BASE_LR, "n": S.N_ITER}]
            if steps:
                capc, _ = S.force_cap_guide(model, x_raw[i:j])
                gs.append({"fn": capc, "steps": set(steps), "lr": S.BASE_LR * sc, "n": S.N_ITER, "la": la,
                           "slice_fn": lambda p, q, i=i: S.force_cap_guide(model, x_raw[i + p:i + q])[0]})
            if own_loop:
                return sample_la(model, value[i:j], mask[i:j], gs, g)
            return model.sample(value=value[i:j], mask=mask[i:j], guides=gs, generator=g)
        return S.run_chunks(model, seed, n, a.chunk, fn)

    def implied(seed, out_norm):
        def fn(i, j, g):
            return model.sample(value=out_norm[i:j].to(model.device), mask=kin_mask.expand(j - i, -1, -1), generator=g)
        return S.run_chunks(model, seed + 7919, n, a.chunk, fn)

    def vforce(norm):
        return model.unnormalize(norm.to(model.device)).cpu().numpy()[:, :, VF] / gd.G

    # the copied loop must be the sweep's sampler when no lookahead is asked for
    chk = (steered(a.seeds[0], tuple(BLOCKS["0-4"]), 4.0, 0, True) - steered(a.seeds[0], tuple(BLOCKS["0-4"]), 4.0, 0, False)).abs().max()
    print(f"copied sampling loop vs motion/gd.py on a capped arm: max abs difference {float(chk):.2e}", flush=True)
    assert float(chk) < 1e-4, "the copied loop does not reproduce motion/gd.py"

    per = {}
    for seed in a.seeds:
        ref = steered(seed, (), 0.0, 0)
        rp = os.path.join(a.ref_dir, f"force_ref_s{seed}.pt")
        if os.path.exists(rp) and not a.dry:
            d = (ref - torch.load(rp, map_location="cpu")).abs()
            print(f"  seed {seed}: uncapped run vs the sweep's stored one: max abs difference {float(d.max()):.2e}", flush=True)
        f_ref, fi_ref = vforce(ref), vforce(implied(seed, ref))
        pk_ref, pki_ref = f_ref.max((1, 2)), fi_ref.max((1, 2))
        for name, steps, sc, la in arms:
            t0 = time.time()
            out = steered(seed, steps, sc, la)
            f, fi = vforce(out), vforce(implied(seed, out))
            hit, ihit = (pk_ref - f.max((1, 2))) / asked, (pki_ref - fi.max((1, 2))) / asked
            mot = (out - ref)[..., kin].abs().mean(dim=(1, 2)).numpy()
            for act in ("walk", "run"):
                m = acts == act
                if m.any():
                    per.setdefault((name, sc, la, act), []).append(
                        {"seed": seed, "hit": float(hit[m].mean()), "implied_hit": float(ihit[m].mean()),
                         "motion_change": float(mot[m].mean())})
            w = per[(name, sc, la, "walk")][-1]
            print(f"  seed {seed} {name:4s} x{sc:<3g} lookahead {la:2d}  walk: hit {w['hit']:5.2f}  backed by motion "
                  f"{w['implied_hit']:5.2f}  motion change {w['motion_change']:.2f}   {time.time() - t0:.0f} s", flush=True)
    table = []
    for (name, sc, la, act), recs in per.items():
        row = {"window": name, "strength": sc, "lookahead": la, "activity": act, "seeds": len(recs)}
        for k in ("hit", "implied_hit", "motion_change"):
            v = np.array([r[k] for r in recs])
            row[k], row[k + "_sd"] = float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else None)
        table.append(row)
    with open(os.path.join(a.out, "force_lookahead.json"), "w") as fh:
        json.dump({"rows": table, "definition": __doc__.split("Run:")[0].strip()}, fh, indent=1)
    for act in ("walk", "run"):
        print(f"\n{act}: window, strength | lookahead -> hit in force channels / hit backed by motion / motion change")
        keys = sorted({(r["window"], r["strength"]) for r in table})
        for wn, sc in keys:
            cells = []
            for r in sorted((r for r in table if r["window"] == wn and r["strength"] == sc and r["activity"] == act),
                            key=lambda r: r["lookahead"]):
                cells.append(f"n={r['lookahead']:2d}: {r['hit']:5.2f}/{r['implied_hit']:5.2f}/{r['motion_change']:.2f}")
            print(f"  {wn:4s} x{sc:<3g} | " + "   ".join(cells))
    print("LOOKAHEAD_OK", flush=True)


if __name__ == "__main__":
    main()
