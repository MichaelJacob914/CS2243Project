"""exp30c: Tight bounded control (c in {0.25, 0.5}) sweep for DiT-XL-2-256 noise_opt (n=64).

Complements prod_redirect and prod_sr4x (which ran c in {1.0, 2.0}) on the exact same 64 seeds (2000..2063),
producing a complete 4-bound curve c in {0.25, 0.5, 1.0, 2.0} x k in {0, 4, 8, 12, 16, 19}.
Requeue-safe.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_image_steering import DiTSteerer, REDIRECT_PAIRS, degrade_sr4x  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_samples", type=int, default=64)
    ap.add_argument("--ks", default="0,4,8,12,16,19")
    ap.add_argument("--bounds", default="0.25,0.5")
    ap.add_argument("--opt_steps", type=int, default=12)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "tight_bounds.csv")
    fields = [
        "task", "sample_id", "pair", "k", "bound_c",
        "rn_tgt_prob", "cn_tgt_prob", "cn_tgt_hit", "cn_src_prob", "cn_max_prob",
        "psnr", "obs_mse", "elapsed_s",
    ]
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["task"], int(r["sample_id"]), int(r["k"]), float(r["bound_c"])))
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    ks = [int(x) for x in args.ks.split(",")]
    bounds = [float(x) for x in args.bounds.split(",")]
    steerer = DiTSteerer(device="cuda", K=20, cfg_scale=2.0)
    t_start = time.time()

    for task in ["redirect", "sr4x"]:
        for sid in range(args.n_samples):
            if all((task, sid, k, c) in done for k in ks for c in bounds):
                continue
            y_src, y_tgt, pname = REDIRECT_PAIRS[sid % len(REDIRECT_PAIRS)]
            class_ids = torch.tensor([y_src], device=steerer.device, dtype=torch.long)
            gen0 = torch.Generator(device=steerer.device).manual_seed(2000 + sid)
            z0 = torch.randn((1, 4, 32, 32), generator=gen0, device=steerer.device)

            x_true, y_obs = None, None
            if task == "sr4x":
                gen_gt = torch.Generator(device=steerer.device).manual_seed(9000 + sid)
                z_gt = steerer.denoise_range(
                    torch.randn((1, 4, 32, 32), generator=gen_gt, device=steerer.device), 0, 20, class_ids
                )
                x_true = steerer.decode(z_gt)
                gen_n = torch.Generator(device=steerer.device).manual_seed(9500 + sid)
                y_obs = (degrade_sr4x(x_true) + 0.02 * torch.randn((1, 3, 64, 64), generator=gen_n, device=steerer.device)).clamp(0, 1)
                energy_fn = steerer.make_energy_fn("sr4x", y_obs=y_obs)
                eval_ytgt = None
            else:
                energy_fn = steerer.make_energy_fn("redirect", y_tgt=y_tgt)
                eval_ytgt = y_tgt

            prefixes = [z0]
            z_cur = z0
            for j in range(19):
                z_cur = steerer.denoise_range(z_cur, j, j + 1, class_ids)
                prefixes.append(z_cur)

            for c in bounds:
                for k in ks:
                    if (task, sid, k, c) in done:
                        continue
                    t0 = time.time()
                    gen_wi = torch.Generator(device=steerer.device).manual_seed(30000 + sid * 100 + k)
                    w_init = z0 if k == 0 else torch.randn((1, 4, 32, 32), generator=gen_wi, device=steerer.device)
                    z_o = steerer.run_noise_opt(
                        prefixes[k], k, class_ids, energy_fn=energy_fn,
                        bound_c=c, opt_steps=args.opt_steps, lr=0.15, w_init=w_init,
                    )
                    img_o = steerer.decode(z_o)
                    m = steerer.eval_metrics(img_o, y_src=y_src, y_tgt=eval_ytgt, x_true=x_true, y_obs=y_obs)
                    row = dict(
                        task=task, sample_id=sid, pair=pname, k=k, bound_c=c,
                        rn_tgt_prob=m.get("rn_tgt_prob", ""), cn_tgt_prob=m.get("cn_tgt_prob", ""),
                        cn_tgt_hit=m.get("cn_tgt_hit", ""), cn_src_prob=m.get("cn_src_prob", ""),
                        cn_max_prob=m.get("cn_max_prob", ""), psnr=m.get("psnr", ""),
                        obs_mse=m.get("obs_mse", ""), elapsed_s=round(time.time() - t0, 2),
                    )
                    with open(csv_path, "a", newline="") as f:
                        csv.DictWriter(f, fieldnames=fields).writerow(row)
                    done.add((task, sid, k, c))
            if (sid + 1) % 8 == 0:
                print(f"[{task}] {sid+1}/{args.n_samples} done | elapsed {time.time()-t_start:.1f}s", flush=True)

    print("TIGHT BOUNDS DONE ->", csv_path)


if __name__ == "__main__":
    main()
