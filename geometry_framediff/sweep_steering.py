"""Stage 2 on FrameDiff: the same gradient guidance, the same seeds, only the steps at which it acts change.

Seeds: sample i always starts from the same initial frames and uses the same noise stream (fd.Streams), whatever
the arm, so every steered backbone has an unsteered twin.

Goals (guidance acts on the translations through the network's clean estimate; rotations are left to the model):
  rg     coarse  loss = L * (Rg(x0_hat) - 0.8 * Rg of the seed's own unsteered backbone)^2
  helix  mid     loss = -(L - 4) * helix proxy(x0_hat)     (spec formula; the factor only rescales the strength)
Guidance form (same as the motion domain): at an active step, x_t <- x_t - strength * d loss / d x_t with the
gradient taken through the network, then the ordinary sampling step.

Arms: 'window' = active on steps [k, k + width * T) for k / T in --kfracs; 'all' = every step; 'none'.
Every arm is run at each strength of the goal's grid, so that drift can be compared at matched target hit.

Metrics per sample (means over seeds go to sweep.json):
  rg_hit        (Rg_base - Rg) / (0.2 Rg_base): 0 = unsteered, 1 = the requested 20 % reduction
  helix_hit     (helix proxy - base) / 0.10:    0 = unsteered, 1 = +0.10 (a normalisation, the loss has no target)
  rmsd          Kabsch CA RMSD to the unsteered twin (A);  shape_rmsd: the same after rescaling to the twin's Rg
  tm_drift      1 - TM-score (TM-align) to the unsteered twin
  rg_drift      |Rg - Rg_base| / Rg_base;  helix_proxy_drift, helix_frac_drift: absolute change
  ca_mae        mean | |p_{i+1} - p_i| - 3.8 A |;  clash_rate: pairs |i - j| >= 2 closer than 3.0 A
  diverged      share of samples that blew up (a CA further than 200 A from the centroid, or non-finite); such
                samples are NaN in every other metric, and a row with more than 5 % of them is blanked

One file per arm under --out; finished arms are skipped, so a requeued job resumes.

Run:  python -I geometry_framediff/sweep_steering.py --fd-root <clone> --cache <dir> --out <raw dir>
          --results results/geometry_framediff [--dry]
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch

import fd as FD
import observables as OB
from xdomain import common as C

HELIX_REQUEST = 0.10
GOALS = {
    "rg": {"target": "rg_hit", "target_label": "fraction of the requested 20 % Rg reduction achieved",
           "drift": ["rmsd", "shape_rmsd", "tm_drift", "helix_proxy_drift", "helix_frac_drift"],
           "validity": ["ca_mae", "clash_rate", "diverged"], "higher_is_better": True, "scale": "coarse", "feature": "rg",
           "match_levels": [0.5, 0.8], "extra": ["rg_rel_err"]},
    "helix": {"target": "helix_hit", "target_label": "helix proxy gain / 0.10",
              "drift": ["rmsd", "tm_drift", "rg_drift", "shape_rmsd"],
              "validity": ["ca_mae", "clash_rate", "diverged"], "higher_is_better": True, "scale": "mid",
              "feature": "helix_proxy", "match_levels": [0.25, 0.5], "extra": ["helix_frac_gain"]},
}


DIVERGED_A = 200.0      # a sample with any CA further than this from the centroid counts as diverged


def metrics(ca: np.ndarray, base: np.ndarray, fb: dict) -> dict:
    """Per-sample metrics; diverged or non-finite samples get NaN everywhere (their share is `diverged`)."""
    ca = np.array(ca, dtype=np.float64)
    c = ca - np.nanmean(ca, axis=1, keepdims=True)
    bad = ~np.isfinite(ca).all((1, 2)) | (np.nan_to_num(np.abs(c), nan=np.inf).max((1, 2)) > DIVERGED_A)
    ca[bad] = np.nan
    out = _metrics(ca, base, fb)
    for v in out.values():
        v[bad] = np.nan
    out["diverged"] = bad.astype(np.float64)
    return out


def _metrics(ca: np.ndarray, base: np.ndarray, fb: dict) -> dict:
    with np.errstate(all="ignore"):
        f = OB.full(ca)
    rg_scaled = ca - ca.mean(1, keepdims=True)
    rg_scaled = rg_scaled * (fb["rg"] / np.maximum(f["rg"], 1e-6))[:, None, None]
    return {
        "rg_hit": (fb["rg"] - f["rg"]) / (0.2 * fb["rg"]),
        "rg_rel_err": np.abs(f["rg"] - 0.8 * fb["rg"]) / (0.8 * fb["rg"]),
        "helix_hit": (f["helix_proxy"] - fb["helix_proxy"]) / HELIX_REQUEST,
        "helix_frac_gain": f["helix_frac"] - fb["helix_frac"],
        "rmsd": OB.kabsch_rmsd(ca, base), "shape_rmsd": OB.kabsch_rmsd(rg_scaled, base),
        "tm_drift": 1.0 - OB.tm_score(ca, base),
        "rg_drift": np.abs(f["rg"] - fb["rg"]) / fb["rg"],
        "helix_proxy_drift": np.abs(f["helix_proxy"] - fb["helix_proxy"]),
        "helix_frac_drift": np.abs(f["helix_frac"] - fb["helix_frac"]),
        "ca_mae": f["ca_mae"], "clash_rate": f["clash_rate"],
        "rg": f["rg"], "helix_proxy": f["helix_proxy"], "helix_frac": f["helix_frac"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--L", type=int, default=100)
    ap.add_argument("--T", type=int, default=100)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise-scale", type=float, default=FD.NOISE_SCALE)
    ap.add_argument("--goals", default="rg,helix")
    ap.add_argument("--kfracs", default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--width", type=float, default=0.1)
    ap.add_argument("--scales-rg", default="0.03,0.1,0.3,1,3,10")
    ap.add_argument("--scales-helix", default="1,3,10,30,100,300")
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--grad-batch", type=int, default=50)
    ap.add_argument("--tag", default="")
    ap.add_argument("--arms", default="window", choices=("window", "suffix"),
                    help="window: steps [k, k + width); suffix: steps [k, T), i.e. skip the first k steps")
    ap.add_argument("--control", default="grad", choices=("grad", "flip", "random"),
                    help="grad = the guidance under study; flip / random = controls (see fd.FrameDiff.run)")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if a.dry:
        a.T, a.n, a.kfracs = 10, 4, "0.0,0.5"
        a.scales_rg, a.scales_helix = "1,10", "1,10"
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t00 = time.time()
    m = FD.FrameDiff(a.fd_root, a.cache, dev)
    L, T, ns = a.L, a.T, a.noise_scale
    ids = np.arange(a.n)
    kfracs = [float(v) for v in a.kfracs.split(",")]
    width = max(1, int(round(a.width * T)))
    scales = {"rg": [float(v) for v in a.scales_rg.split(",")], "helix": [float(v) for v in a.scales_helix.split(",")]}
    goals = [g for g in a.goals.split(",") if g]
    print(f"[sweep] device {dev}, L {L}, T {T}, N {a.n}, window {width} steps, goals {goals}, scales {scales}", flush=True)

    fbase = os.path.join(a.out, "base.npz")
    if os.path.exists(fbase):
        base = np.load(fbase)["x"]
    else:
        t0 = time.time()
        base = m.sample(ids, L, T, a.seed, batch=a.batch, noise_scale=ns)["x"].numpy()
        np.savez(fbase, x=base)
        print(f"[sweep] unsteered: {a.n} runs in {time.time() - t0:.0f} s", flush=True)
    fb = OB.full(base)
    rg_target = torch.from_numpy(0.8 * fb["rg"]).float()
    print(f"[sweep] unsteered: Rg {fb['rg'].mean():.2f} +- {fb['rg'].std():.2f} A, helix proxy "
          f"{fb['helix_proxy'].mean():.3f} +- {fb['helix_proxy'].std():.3f}, helix fraction {np.nanmean(fb['helix_frac']):.3f}, "
          f"CA error {fb['ca_mae'].mean():.3f} A, clash rate {fb['clash_rate'].mean():.5f}", flush=True)

    def guide_factory(goal):
        if goal == "rg":
            return lambda sl: (lambda x0, tgt=rg_target[sl].to(m.device): L * (OB.rg_t(x0) - tgt) ** 2)
        return lambda sl: (lambda x0: -(L - 4) * OB.helix_proxy_t(x0))

    rows = []
    mb = metrics(base, base, fb)
    for goal in goals:
        rows.append(C.sweep_row(goal, "none", None, 0.0, 0.0, mb))
        if a.arms == "suffix":
            arms = [("window", kf, range(int(round(kf * T)), T)) for kf in kfracs if kf > 0]
        else:
            arms = [("window", kf, range(int(round(kf * T)), min(int(round(kf * T)) + width, T))) for kf in kfracs]
        arms.append(("all", None, range(T)))
        for arm, kf, steps in arms:
            for s in scales[goal]:
                name = f"{goal}_{arm}_{'x' if kf is None else '%.2f' % kf}_s{s:g}.npz"
                fp = os.path.join(a.out, name)
                if os.path.exists(fp):
                    ca = np.load(fp)["x"]
                else:
                    t0 = time.time()
                    ca = m.sample(ids, L, T, a.seed, batch=a.grad_batch, noise_scale=ns, guide=guide_factory(goal),
                                  guide_steps=steps, guide_scale=s, guide_mode=a.control)["x"].numpy()
                    np.savez(fp + ".tmp.npz", x=ca)
                    os.replace(fp + ".tmp.npz", fp)
                    print(f"[sweep] {name[:-4]}: {time.time() - t0:.0f} s", flush=True)
                mt = metrics(ca, base, fb)
                div = float(mt["diverged"].mean())
                if div > 0.05:          # survivors' means would be misleading: blank the row, keep the share
                    mt = {k: (v if k == "diverged" else np.full(len(v), np.nan)) for k, v in mt.items()}
                r = C.sweep_row(goal, arm, kf, (len(steps) / T), s, mt, diverged_frac=div)
                rows.append(r)
                tk = GOALS[goal]["target"]
                print(f"[sweep]   {goal} {arm} k {kf} strength {s:g}: {tk} {r[tk]:.3f}, rmsd {r['rmsd']:.2f} A, "
                      f"tm drift {r['tm_drift']:.3f}, CA error {r['ca_mae']:.3f} A, clash {r['clash_rate']:.5f}", flush=True)

    gmeta = {g: {k: v for k, v in GOALS[g].items()} for g in goals}
    matched = {}
    for g in goals:
        for level in GOALS[g]["match_levels"]:
            for other in GOALS[g]["drift"] + GOALS[g]["validity"]:
                matched[f"{g}|{level}|{other}"] = C.matched_frontier(rows, g, GOALS[g]["target"], other, level)
    meta = {
        "L": L, "noise_scale": ns, "seed": a.seed, "n": int(a.n), "width_steps": width, "kfracs": kfracs, "scales": scales,
        "control": a.control, "arms": a.arms,
        "guidance": "x_t <- x_t - strength * d loss / d x_t (gradient through the network's clean estimate, rotations "
                    "and self-conditioning input fixed, translations re-centred), then the ordinary step",
        "loss": {"rg": "L * (Rg(x0_hat) - 0.8 Rg_base)^2", "helix": "-(L - 4) * helix proxy(x0_hat)"},
        "helix_request": HELIX_REQUEST, "matched_frontier": matched,
        "unsteered": {k: [float(np.nanmean(v)), float(np.nanstd(v))] for k, v in fb.items()},
        "weights_sha256": FD.CKPT_SHA256, "dry": bool(a.dry), "seconds": round(time.time() - t00, 1),
    }
    payload = C.sweep_payload("FrameDiff backbones", "FrameDiff (paper_weights), L = %d, T = %d" % (L, T), T, gmeta, rows, meta)
    os.makedirs(a.results, exist_ok=True)
    name = "sweep" + a.tag
    C.save_json(os.path.join(a.results, name + ".json"), payload)
    C.plot_sweep(payload, os.path.join(a.results, name + ".png"))
    for key, v in matched.items():
        print(f"[sweep] matched {key}: " + ", ".join(f"{k}: {x:.3f}" for k, x in v.items()), flush=True)
    print(f"[sweep] done in {time.time() - t00:.0f} s", flush=True)


if __name__ == "__main__":
    main()
