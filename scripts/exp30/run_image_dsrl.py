"""exp30b: Black-box RL on the injected noise (DSRL-on-images) for DiT-XL-2-256 (K=20 DDIM).

Trains a small residual-ConvNet noise actor pi_phi(z_k, class_id) -> w in [-c, c] injected at denoising
step k using pure black-box RL (group-normalized REINFORCE / GRPO, ZERO backprop through DiT or VAE).
Sweeps k in {0, 4, 8, 12, 16, 19} on two tasks (redirect, dual_warm) and evaluates deterministically
on 16 held-out seeds (8 ImageNet pairs x 2 seeds) with independent ConvNeXt-Base.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_image_steering import DiTSteerer, REDIRECT_PAIRS  # noqa: E402


class NoiseActor(nn.Module):
    """Lightweight DSRL-style noise policy mapping (z_k, class_id) -> bounded mean w in [-c, c]."""

    def __init__(self, bound_c: float = 1.5, hidden: int = 64, n_classes: int = 1001):
        super().__init__()
        self.bound_c = bound_c
        self.cls_emb = nn.Embedding(n_classes, hidden)
        self.conv_in = nn.Conv2d(4, hidden, 3, padding=1)
        self.block1 = nn.Sequential(nn.GroupNorm(8, hidden), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1))
        self.block2 = nn.Sequential(nn.GroupNorm(8, hidden), nn.SiLU(), nn.Conv2d(hidden, hidden, 3, padding=1))
        self.conv_out = nn.Conv2d(hidden, 4, 3, padding=1)
        # Zero-init output layer so initial actor outputs mu = 0 -> w ~ N(0, sigma^2 I) on-manifold
        nn.init.zeros_(self.conv_out.weight)
        nn.init.zeros_(self.conv_out.bias)

    def forward(self, z_k: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        h = self.conv_in(z_k) + self.cls_emb(class_ids)[:, :, None, None]
        h = h + self.block1(h)
        h = h + self.block2(h)
        return self.bound_c * torch.tanh(self.conv_out(h))


def train_and_eval_k(
    steerer: DiTSteerer,
    task: str,
    k: int,
    n_updates: int = 100,
    group_size: int = 8,
    bound_c: float = 1.5,
    sigma: float = 0.6,
    lr: float = 3e-4,
    n_eval: int = 16,
):
    device = steerer.device
    actor = NoiseActor(bound_c=bound_c).to(device)
    opt = torch.optim.Adam(actor.parameters(), lr=lr)

    # Pre-sample 32 training prefix states (distinct from held-out eval seeds 2000..2063)
    train_pool = []
    with torch.no_grad():
        for idx in range(32):
            y_src, y_tgt, pname = REDIRECT_PAIRS[idx % len(REDIRECT_PAIRS)]
            c_id = torch.tensor([y_src], device=device, dtype=torch.long)
            gen = torch.Generator(device=device).manual_seed(70000 + idx)
            z0 = torch.randn((1, 4, 32, 32), generator=gen, device=device)
            gen_wb = torch.Generator(device=device).manual_seed(80000 + idx * 100 + k)
            w_base = z0 if k == 0 else torch.randn((1, 4, 32, 32), generator=gen_wb, device=device)
            z_k = z0 if k == 0 else steerer.denoise_range(z0, 0, k, c_id)
            train_pool.append((z_k, w_base, c_id, y_src, y_tgt, pname))

    def apply_on_manifold(w_base_b: torch.Tensor, delta_w: torch.Tensor) -> torch.Tensor:
        """Variance-preserving residual on the N(0, I) shell so mu=0 is exact base/r<k> for EVERY k (incl. k=0)."""
        comb = w_base_b + delta_w
        return comb / comb.std(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)

    t0 = time.time()
    curve = []
    for step in range(n_updates):
        z_k, w_base, c_id, y_src, y_tgt, _ = train_pool[step % len(train_pool)]
        energy_fn = steerer.make_energy_fn(task, y_tgt=y_tgt if task == "redirect" else None)

        mu = actor(z_k, c_id)  # (1, 4, 32, 32), residual perturbation in [-c, c]
        with torch.no_grad():
            eps = torch.randn((group_size, 4, 32, 32), device=device)
            delta_w = (mu.detach() + sigma * eps).clamp(-bound_c, bound_c)
            c_b = c_id.expand(group_size)
            zk_b = z_k.expand(group_size, -1, -1, -1)
            wb_b = w_base.expand(group_size, -1, -1, -1)
            w_eff = apply_on_manifold(wb_b, delta_w)
            z_in = steerer.renoise_at_k(zk_b, k, w_eff, c_b)
            z_out = steerer.denoise_range(z_in, k, steerer.K, c_b)
            imgs = steerer.decode(z_out)
            rewards = -energy_fn(imgs)  # (G,), higher = better
            adv = (rewards - rewards.mean()) / (rewards.std() + 1e-6)

        # Group-normalized policy gradient + mild L2 anchor on delta_w
        mu_b = mu.expand(group_size, -1, -1, -1)
        log_prob = -0.5 * (((delta_w - mu_b) / sigma) ** 2).mean(dim=(1, 2, 3))
        pg_loss = -(adv * log_prob).mean() + 0.02 * (mu ** 2).mean()

        opt.zero_grad()
        pg_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0)
        opt.step()

        if (step + 1) % 30 == 0:
            curve.append((step + 1, float(rewards.mean().item())))

    # Deterministic held-out evaluation on exact exp30 eval seeds (2000 .. 2000 + n_eval - 1)
    actor.eval()
    eval_rows = []
    with torch.no_grad():
        for sid in range(n_eval):
            y_src, y_tgt, pname = REDIRECT_PAIRS[sid % len(REDIRECT_PAIRS)]
            c_id = torch.tensor([y_src], device=device, dtype=torch.long)
            gen0 = torch.Generator(device=device).manual_seed(2000 + sid)
            z0 = torch.randn((1, 4, 32, 32), generator=gen0, device=device)
            gen_wb = torch.Generator(device=device).manual_seed(30000 + sid * 100 + k)
            w_base = z0 if k == 0 else torch.randn((1, 4, 32, 32), generator=gen_wb, device=device)
            z_k = z0 if k == 0 else steerer.denoise_range(z0, 0, k, c_id)
            delta_det = actor(z_k, c_id)
            w_eff = apply_on_manifold(w_base, delta_det)
            z_in = steerer.renoise_at_k(z_k, k, w_eff, c_id)
            z_out = steerer.denoise_range(z_in, k, steerer.K, c_id)
            img = steerer.decode(z_out)
            m = steerer.eval_metrics(img, y_src=y_src, y_tgt=y_tgt if task == "redirect" else None)
            if task == "dual_warm":
                ef = steerer.make_energy_fn("dual_warm")
                m["proxy_energy"] = float(ef(img).item())
            m.update(dict(
                task=task, k=k, sample_id=sid, pair=pname, y_src=y_src,
                y_tgt=y_tgt if task == "redirect" else "", train_s=round(time.time() - t0, 1),
            ))
            eval_rows.append(m)

    print(f"[DSRL {task} k={k:2d}] trained {n_updates}x{group_size} in {time.time()-t0:.1f}s | curve={curve}", flush=True)
    return eval_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="redirect,dual_warm")
    ap.add_argument("--ks", default="0,4,8,12,16,19")
    ap.add_argument("--n_updates", type=int, default=100)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--bound_c", type=float, default=1.5)
    ap.add_argument("--n_eval", type=int, default=16)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, "dsrl_results.csv")
    fields = [
        "task", "k", "sample_id", "pair", "y_src", "y_tgt",
        "rn_src_prob", "cn_src_prob", "rn_tgt_prob", "cn_tgt_prob",
        "rn_tgt_hit", "cn_tgt_hit", "cn_max_prob", "proxy_energy", "train_s",
    ]
    done_tk = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done_tk.add((r["task"], int(r["k"])))
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    steerer = DiTSteerer(device="cuda", K=20, cfg_scale=2.0)
    ks = [int(x) for x in args.ks.split(",")]
    for task in args.tasks.split(","):
        for k in ks:
            if (task, k) in done_tk:
                print(f"[DSRL {task} k={k}] already done, skipping.")
                continue
            rows = train_and_eval_k(
                steerer, task, k, n_updates=args.n_updates, group_size=args.group_size,
                bound_c=args.bound_c, n_eval=args.n_eval,
            )
            with open(csv_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                for r in rows:
                    w.writerow({col: r.get(col, "") for col in fields})
    print("DSRL SWEEP DONE ->", csv_path)


if __name__ == "__main__":
    main()
