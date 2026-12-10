"""Stage 6: does the starting distribution's shape matter?

Standard diffusion starts from isotropic Gaussian noise. But the gait model's top 8 principal directions decide
81-100% of every coarse feature. This script tests whether concentrating variance on those directions — or
removing it from them — changes the output's features WITHOUT any gradient guidance.

Three starting distributions, all with the same total variance (= same norm in expectation):
  gaussian     standard isotropic N(0, I)
  amplified    2x variance on the top K PCs, reduced elsewhere to keep ||x||^2 constant
  suppressed   0.5x variance on the top K PCs, increased elsewhere to keep ||x||^2 constant

For each, we generate B samples and measure speed, peak force, cadence, and feature spread.
Then we add guidance (force cap at step 3, the best step) on top of each starting distribution and compare.

Run:  python -I motion/stage6_shaped_noise.py --gd-root <clone> --out <dir> --seed 0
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
import stage2_sweep as s2

WINDOW = gd.WINDOW
D = WINDOW * 63
KS = [2, 4, 8, 16, 32]
AMPLIFY = [0.5, 1.5, 2.0, 3.0]
B_FRESH = 4096
GUIDE_STEPS = (3,)
GUIDE_SCALES = (4.0, 16.0)


def compute_pca(model, n, seed, chunk=256):
    """PCA of the model's unconditional samples in flattened space."""
    g = torch.Generator().manual_seed(seed + 999)
    samples = []
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        samples.append(model.sample(j - i, generator=g).cpu().view(j - i, -1))
    X = torch.cat(samples, 0).float()
    X = X - X.mean(0)
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    return Vt, S


def shaped_noise(B, Vt, K, amplify, seed):
    """Generate noise with amplified or suppressed variance along the top K PCs.

    Total expected squared norm is kept at D (same as standard Gaussian) by scaling the
    complementary subspace: if the top K get factor `amplify`, the remaining D-K directions
    get factor sqrt((D - K * amplify^2) / (D - K)) so that K * a^2 + (D-K) * c^2 = D.
    """
    g = torch.Generator().manual_seed(seed)
    z = torch.randn((B, D), generator=g)
    VK = Vt[:K].float()
    proj = z @ VK.T  # (B, K)
    comp = z - proj @ VK  # complement
    a = amplify
    c2 = (D - K * a ** 2) / max(D - K, 1)
    if c2 < 0.01:
        c2 = 0.01  # floor to avoid collapsing the complement
    c = c2 ** 0.5
    shaped = a * (proj @ VK) + c * comp
    return shaped.view(B, WINDOW, 63)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gd-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    base = gd.GaitDiffusion(a.gd_root, device=dev)
    B = 32 if a.dry else 256
    chunk = 64 if a.dry else 256
    n_fresh = 256 if a.dry else B_FRESH
    t0 = time.time()

    # Compute PCA of model samples
    print(f"Computing PCA from {n_fresh} samples...", flush=True)
    Vt, S = compute_pca(base, n_fresh, a.seed, chunk)
    print(f"  top singular values: {S[:8].tolist()}", flush=True)
    print(f"  PCA done ({time.time() - t0:.0f} s)", flush=True)

    path = os.path.join(a.out, f"shaped_noise_s{a.seed}{'_dry' if a.dry else ''}.json")
    res = {"seed": a.seed, "B": B, "n_fresh": n_fresh, "top_singular": S[:32].tolist(), "arms": []}

    def measure(x_T, label, amplify_factor=1.0, K=0):
        """Sample with the given starting noise and measure features."""
        samples = []
        for i in range(0, len(x_T), chunk):
            j = min(i + chunk, len(x_T))
            samples.append(base.sample(x_T=x_T[i:j]).cpu())
        out = torch.cat(samples, 0)
        f = gd.features(base.unnormalize(out.to(dev)).cpu().numpy())
        gait = np.isfinite(f["step_time_s"]) & (f["peak_vgrf_bw"] > 0.9) & (np.abs(f["mean_vgrf_bw"] - 1.0) < 0.2)
        row = {
            "label": label, "K": K, "amplify": amplify_factor,
            "n_gait": int(gait.sum()), "n": len(x_T),
            "speed_mean": float(np.nanmean(f["speed"][gait])) if gait.any() else None,
            "speed_std": float(np.nanstd(f["speed"][gait])) if gait.any() else None,
            "peak_force_mean": float(np.nanmean(f["peak_vgrf_bw"][gait])) if gait.any() else None,
            "peak_force_std": float(np.nanstd(f["peak_vgrf_bw"][gait])) if gait.any() else None,
            "cadence_mean": float(np.nanmean(f["cadence_spm"][gait])) if gait.any() else None,
            "cadence_std": float(np.nanstd(f["cadence_spm"][gait])) if gait.any() else None,
            "noise_norm": float(x_T.view(len(x_T), -1).norm(dim=1).mean()),
        }
        return row, out, gait

    # Baseline: standard Gaussian
    g0 = torch.Generator().manual_seed(a.seed * 1000 + 1)
    x_gauss = torch.randn((B, WINDOW, 63), generator=g0)
    row_g, out_g, gait_g = measure(x_gauss, "gaussian")
    res["arms"].append(row_g)
    print(f"gaussian: {row_g['n_gait']} gait, speed {row_g['speed_mean']:.3f} +- {row_g['speed_std']:.3f}, "
          f"force {row_g['peak_force_mean']:.3f}, norm {row_g['noise_norm']:.1f} ({time.time() - t0:.0f} s)", flush=True)

    # Shaped starting distributions
    ks_to_test = KS[:3] if a.dry else KS
    amps_to_test = AMPLIFY[:2] if a.dry else AMPLIFY
    for K in ks_to_test:
        for amp in amps_to_test:
            x_shaped = shaped_noise(B, Vt, K, amp, a.seed * 1000 + 1)
            label = f"K{K}_x{amp}"
            row, _, _ = measure(x_shaped, label, amp, K)
            res["arms"].append(row)
            print(f"{label}: {row['n_gait']} gait, speed {row['speed_mean']:.3f} +- {row['speed_std']:.3f}, "
                  f"force {row['peak_force_mean']:.3f}, norm {row['noise_norm']:.1f} ({time.time() - t0:.0f} s)", flush=True)

    # Now: guidance on top of each starting distribution
    # Force cap at step 3 (the best step for nonlinear target)
    print("\n--- Adding force-cap guidance at step 3 ---", flush=True)
    ref_raw_g = base.unnormalize(out_g.to(dev)).cpu()
    for start_label, x_T_base in [("gaussian", x_gauss)]:
        for sc in GUIDE_SCALES:
            ref_raw = base.unnormalize(torch.cat([base.sample(x_T=x_T_base[i:i+chunk]).cpu()
                                                   for i in range(0, B, chunk)], 0).to(dev)).cpu()
            cap_fn, _ = s2.force_cap_guide(base, ref_raw)

            def gen(i, j):
                return base.sample(x_T=x_T_base[i:j],
                                   guides=[{"fn": cap_fn, "steps": GUIDE_STEPS, "lr": s2.BASE_LR * sc, "n": 5}]).cpu()
            guided = torch.cat([gen(i, min(i + chunk, B)) for i in range(0, B, chunk)], 0)
            f = gd.features(base.unnormalize(guided.to(dev)).cpu().numpy())
            gait = np.isfinite(f["step_time_s"]) & (f["peak_vgrf_bw"] > 0.9)
            ref_f = gd.features(ref_raw.numpy())
            asked = (1.0 - s2.CAP) * ref_f["peak_vgrf_bw"]
            hit = (ref_f["peak_vgrf_bw"] - f["peak_vgrf_bw"]) / np.where(asked > 0, asked, 1)
            row = {"label": f"{start_label}_guided_x{sc:g}", "K": 0, "amplify": 1.0,
                   "n_gait": int(gait.sum()), "n": B,
                   "force_hit": float(np.nanmean(hit[gait])) if gait.any() else None,
                   "speed_mean": float(np.nanmean(f["speed"][gait])) if gait.any() else None,
                   "peak_force_mean": float(np.nanmean(f["peak_vgrf_bw"][gait])) if gait.any() else None,
                   "noise_norm": float(x_T_base.view(B, -1).norm(dim=1).mean())}
            res["arms"].append(row)
            print(f"{row['label']}: force hit {row['force_hit']:.3f}, force {row['peak_force_mean']:.3f} ({time.time() - t0:.0f} s)", flush=True)

    for K in ([4, 8] if a.dry else [4, 8, 16]):
        for amp in ([2.0] if a.dry else [2.0, 3.0]):
            x_shaped = shaped_noise(B, Vt, K, amp, a.seed * 1000 + 1)
            out_shaped = torch.cat([base.sample(x_T=x_shaped[i:i+chunk]).cpu() for i in range(0, B, chunk)], 0)
            ref_raw_s = base.unnormalize(out_shaped.to(dev)).cpu()
            cap_fn_s, _ = s2.force_cap_guide(base, ref_raw_s)
            for sc in GUIDE_SCALES:
                def gen_s(i, j):
                    return base.sample(x_T=x_shaped[i:j],
                                       guides=[{"fn": cap_fn_s, "steps": GUIDE_STEPS, "lr": s2.BASE_LR * sc, "n": 5}]).cpu()
                guided_s = torch.cat([gen_s(i, min(i + chunk, B)) for i in range(0, B, chunk)], 0)
                f_s = gd.features(base.unnormalize(guided_s.to(dev)).cpu().numpy())
                gait_s = np.isfinite(f_s["step_time_s"]) & (f_s["peak_vgrf_bw"] > 0.9)
                ref_f_s = gd.features(ref_raw_s.numpy())
                asked_s = (1.0 - s2.CAP) * ref_f_s["peak_vgrf_bw"]
                hit_s = (ref_f_s["peak_vgrf_bw"] - f_s["peak_vgrf_bw"]) / np.where(asked_s > 0, asked_s, 1)
                row_s = {"label": f"K{K}_x{amp}_guided_x{sc:g}", "K": K, "amplify": amp,
                         "n_gait": int(gait_s.sum()), "n": B,
                         "force_hit": float(np.nanmean(hit_s[gait_s])) if gait_s.any() else None,
                         "speed_mean": float(np.nanmean(f_s["speed"][gait_s])) if gait_s.any() else None,
                         "peak_force_mean": float(np.nanmean(f_s["peak_vgrf_bw"][gait_s])) if gait_s.any() else None,
                         "noise_norm": float(x_shaped.view(B, -1).norm(dim=1).mean())}
                res["arms"].append(row_s)
                print(f"{row_s['label']}: force hit {row_s['force_hit']:.3f}, force {row_s['peak_force_mean']:.3f} ({time.time() - t0:.0f} s)", flush=True)

    json.dump(res, open(path, "w"), indent=1)
    print(f"SHAPED_OK {path}")


if __name__ == "__main__":
    main()
