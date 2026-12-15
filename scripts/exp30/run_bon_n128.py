"""Fast N=128 Best-of-N scaling test on DiT-XL-2-256 dual_warm (n=32 seeds x 6 ks x 128 candidates).
Tests whether scaling N from 16 -> 64 -> 128 causes k=0 Best-of-N to select extreme off-class
warmth outliers (degrading ConvNeXt class integrity), while intermediate k=8-12 preserves the subject.
"""
from __future__ import annotations

import csv
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window/scripts/exp30")
from run_image_steering import DiTSteerer, REDIRECT_PAIRS, img_to_norm  # noqa: E402


def main():
    out_dir = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/runs/prod_bon_n128"
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "bon_n128.csv")
    fields = ["sample_id", "pair", "k", "N", "warmth", "cn_src_prob", "cn_max_prob"]
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    steerer = DiTSteerer(device="cuda", K=20, cfg_scale=2.0)
    ks = [0, 4, 8, 12, 16, 19]
    n_samples = 32
    N_max = 128
    batch = 32  # 4 batches of 32 = 128 candidates
    Ns = [16, 32, 64, 128]
    t0 = time.time()

    for sid in range(n_samples):
        y_src, _, pname = REDIRECT_PAIRS[sid % len(REDIRECT_PAIRS)]
        c_one = torch.tensor([y_src], device="cuda", dtype=torch.long)
        c_b = c_one.expand(batch)
        gen0 = torch.Generator(device="cuda").manual_seed(2000 + sid)
        z0 = torch.randn((1, 4, 32, 32), generator=gen0, device="cuda")

        prefixes = [z0]
        zc = z0
        with torch.no_grad():
            for j in range(19):
                zc = steerer.denoise_range(zc, j, j + 1, c_one)
                prefixes.append(zc)

        for k in ks:
            genw = torch.Generator(device="cuda").manual_seed(50000 + sid * 100 + k)
            warmths, cn_srcs, cn_maxs = [], [], []
            with torch.no_grad():
                for bi in range(N_max // batch):
                    ws = torch.randn((batch, 4, 32, 32), generator=genw, device="cuda")
                    zk_rep = prefixes[k].expand(batch, -1, -1, -1)
                    if k == 0:
                        z_st = ws
                    else:
                        _, a_t, _ = steerer._alpha_pair(k)
                        _, z0_hat, _ = steerer.ddim_step_from_z(zk_rep, k, c_b)
                        z_st = torch.sqrt(a_t) * z0_hat + torch.sqrt(1.0 - a_t) * ws
                    z_end = steerer.denoise_range(z_st, k, 20, c_b)
                    imgs = steerer.decode(z_end)
                    w_val = imgs[:, 0].mean(dim=(1, 2)) - imgs[:, 2].mean(dim=(1, 2))
                    cn_p = F.softmax(steerer.convnext(img_to_norm(imgs)), dim=-1)
                    warmths.append(w_val.cpu())
                    cn_srcs.append(cn_p[:, y_src].cpu())
                    cn_maxs.append(cn_p.max(dim=-1).values.cpu())

            warmths = torch.cat(warmths)
            cn_srcs = torch.cat(cn_srcs)
            cn_maxs = torch.cat(cn_maxs)
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                for N in Ns:
                    bi = int(warmths[:N].argmax().item())
                    w.writerow(dict(
                        sample_id=sid, pair=pname, k=k, N=N,
                        warmth=round(float(warmths[bi]), 5),
                        cn_src_prob=round(float(cn_srcs[bi]), 5),
                        cn_max_prob=round(float(cn_maxs[bi]), 5),
                    ))
        if (sid + 1) % 4 == 0:
            print(f"[bon_n128] {sid+1}/{n_samples} done | elapsed {time.time()-t0:.1f}s", flush=True)
    print("BON N=128 DONE ->", csv_path)


if __name__ == "__main__":
    main()
