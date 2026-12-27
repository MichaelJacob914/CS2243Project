"""exp30: Per-completion DiT-XL-2-256 authority loop for warmth / dual_warm reward.

Exact same prefix latent, renoise_at_k, and denoise_range(k, K) as run_image_steering.py,
with:
  - n_samples = 16 base images (sid = 0..15)
  - auth_m = 32 noises per step (m = 0..31)
  - every step k = 0..19 (K = 20)
  - per-completion CSV rows: sample_id, k, m, warmth, reward, cn_src_prob
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from run_image_steering import DiTSteerer, REDIRECT_PAIRS, img_to_norm


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_samples", type=int, default=16)
    ap.add_argument("--auth_m", type=int, default=32)
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--batch_size", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "authority_warmth.csv")
    summary_path = os.path.join(args.out, "authority_warmth_summary.json")

    fields = ["sample_id", "k", "m", "warmth", "reward", "cn_src_prob"]

    # Resume support: skip already-completed (sample_id, k) pairs
    done_sk = set()
    if os.path.exists(csv_path):
        counts = {}
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                key = (int(r["sample_id"]), int(r["k"]))
                counts[key] = counts.get(key, 0) + 1
        done_sk = {key for key, c in counts.items() if c >= args.auth_m}
        print(f"[resume] found {len(done_sk)} completed (sample_id, k) pairs in {csv_path}")
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    steerer = DiTSteerer(device="cuda", K=args.K, cfg_scale=args.cfg)
    energy_fn = steerer.make_energy_fn("dual_warm")
    t0 = time.time()

    for sid in range(args.n_samples):
        y_src, _, pname = REDIRECT_PAIRS[sid % len(REDIRECT_PAIRS)]
        if all((sid, k) in done_sk for k in range(args.K)):
            continue

        class_ids = torch.tensor([y_src], device=steerer.device, dtype=torch.long)
        gen = torch.Generator(device=steerer.device).manual_seed(1000 + sid)
        z0 = torch.randn((1, 4, 32, 32), generator=gen, device=steerer.device)

        # Precompute prefix latents z_0 .. z_{K-1} (identical to run_image_steering.py)
        prefixes = [z0]
        z_cur = z0
        for j in range(args.K - 1):
            z_cur = steerer.denoise_range(z_cur, j, j + 1, class_ids)
            prefixes.append(z_cur)

        for k in range(args.K):
            if (sid, k) in done_sk:
                continue
            gen_w = torch.Generator(device=steerer.device).manual_seed(50000 + sid * 100 + k)
            ws = torch.randn((args.auth_m, 4, 32, 32), generator=gen_w, device=steerer.device)

            rows = []
            for m_idx in range(0, args.auth_m, args.batch_size):
                w_b = ws[m_idx:m_idx + args.batch_size]
                b = w_b.shape[0]
                c_b = class_ids.expand(b)
                zk_b = prefixes[k].expand(b, -1, -1, -1)
                z_in = steerer.renoise_at_k(zk_b, k, w_b, c_b)
                z_out = steerer.denoise_range(z_in, k, args.K, c_b)
                img_out = steerer.decode(z_out)

                warm = img_out[:, 0].mean(dim=(1, 2)) - img_out[:, 2].mean(dim=(1, 2))
                rew = -energy_fn(img_out)
                src = F.softmax(steerer.convnext(img_to_norm(img_out)).float(), -1)[:, y_src]

                warm_np = warm.detach().cpu().numpy()
                rew_np = rew.detach().cpu().numpy()
                src_np = src.detach().cpu().numpy()
                for j_in_b in range(b):
                    rows.append({
                        "sample_id": sid,
                        "k": k,
                        "m": m_idx + j_in_b,
                        "warmth": float(warm_np[j_in_b]),
                        "reward": float(rew_np[j_in_b]),
                        "cn_src_prob": float(src_np[j_in_b]),
                    })

            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writerows(rows)

        elapsed = time.time() - t0
        print(f"[sid {sid + 1:2d}/{args.n_samples}] ({pname}) done | elapsed {elapsed:.1f}s", flush=True)

    # Compute open(k) and resolved(k) summary directly from the written CSV
    by_sk = {}
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["sample_id"]), int(r["k"]))
            by_sk.setdefault(key, []).append((float(r["warmth"]), float(r["reward"]), float(r["cn_src_prob"])))

    mean_var_warm = []
    mean_var_rew = []
    for k in range(args.K):
        v_w = [np.var([x[0] for x in by_sk[(sid, k)]], ddof=0) for sid in range(args.n_samples)]
        v_r = [np.var([x[1] for x in by_sk[(sid, k)]], ddof=0) for sid in range(args.n_samples)]
        mean_var_warm.append(float(np.mean(v_w)))
        mean_var_rew.append(float(np.mean(v_r)))

    open_warm = [v / mean_var_warm[0] for v in mean_var_warm]
    resolved_warm = [1.0 - o for o in open_warm]
    open_rew = [v / mean_var_rew[0] for v in mean_var_rew]
    resolved_rew = [1.0 - o for o in open_rew]

    def crossing_05(res):
        for k in range(len(res)):
            if res[k] >= 0.5:
                if k == 0:
                    return 0, 0.0
                # linear interpolation between k-1 and k
                r0, r1 = res[k - 1], res[k]
                k_interp = (k - 1) + (0.5 - r0) / max(r1 - r0, 1e-12)
                return k, float(k_interp)
        return None, None

    k_cross_w, k_interp_w = crossing_05(resolved_warm)
    k_cross_r, k_interp_r = crossing_05(resolved_rew)

    summary = {
        "n_samples": args.n_samples,
        "auth_m": args.auth_m,
        "K": args.K,
        "total_rows": sum(len(v) for v in by_sk.values()),
        "mean_var_warmth": mean_var_warm,
        "open_warmth": open_warm,
        "resolved_warmth": resolved_warm,
        "warmth_cross_05_k": k_cross_w,
        "warmth_cross_05_frac": (k_cross_w / args.K) if k_cross_w is not None else None,
        "warmth_cross_05_interp_k": k_interp_w,
        "warmth_cross_05_interp_frac": (k_interp_w / args.K) if k_interp_w is not None else None,
        "open_reward": open_rew,
        "resolved_reward": resolved_rew,
        "reward_cross_05_k": k_cross_r,
        "reward_cross_05_frac": (k_cross_r / args.K) if k_cross_r is not None else None,
        "reward_cross_05_interp_k": k_interp_r,
        "reward_cross_05_interp_frac": (k_interp_r / args.K) if k_interp_r is not None else None,
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY (warmth) ===")
    for k in range(args.K):
        print(f"  t={k:2d}: open={open_warm[k]:.4f}  resolved={resolved_warm[k]:.4f}  (reward resolved={resolved_rew[k]:.4f})")
    print(f"Warmth crosses 0.5 at t={k_cross_w} (frac={summary['warmth_cross_05_frac']}), interp t={k_interp_w:.3f} (frac={summary['warmth_cross_05_interp_frac']:.4f})")
    print(f"Saved CSV: {csv_path} ({summary['total_rows']} rows)")


if __name__ == "__main__":
    main()
