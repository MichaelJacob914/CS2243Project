"""exp30: When should we steer a high-dimensional image diffusion model? (DiT-XL-2-256, K=20 DDIM).

Compares ALL four steering/diagnostic families on the exact same k grid and base seeds:
  1. authority  : latent / pixel / ConvNeXt-feature std across M random noises injected at step k
  2. renoise    : 1 re-noised candidate at step k with no energy (exp29 control)
  3. best_of_n  : N in {2, 4, 8, 16} candidates re-noised at step k, execute lowest-energy one
  4. guidance   : single-step k, 4-step windows, and all-steps L2-clipped gradient guidance (OmniGuide / DPS)
  5. noise_opt  : bounded noise optimization w = c * tanh(u) at step k (DNO/ReNO; inference-time DSRL analogue)

Two tasks:
  - task1 (redirect): semantic redirect across 8 visually related ImageNet class pairs.
      Proxy energy = -log P_ResNet50(y_tgt | img).
      Independent held-out evaluator = ConvNeXt-Base (P_ConvNeXt(y_tgt), top-1 hit, max-prob confidence).
  - task2 (sr4x): 4x super-resolution inverse problem (y = AvgPool4x(x_true) + N(0, 0.02^2)).
      Physical likelihood energy = ||AvgPool4x(img) - y||^2.
      True metrics = PSNR(img, x_true) and P_ConvNeXt(y_src | img).

Requeue-safe: skips (task, method, condition, sample_id) rows already present in OUT/results.csv.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tv_models
from diffusers import DDIMScheduler, DiTPipeline
from PIL import Image
from torch.utils.checkpoint import checkpoint

# 8 visually related ImageNet-1k (source_class, target_class, short_name) pairs
REDIRECT_PAIRS = [
    (207, 208, "golden_to_labrador"),
    (281, 283, "tabby_to_persian"),
    (277, 279, "redfox_to_arcticfox"),
    (294, 296, "brownbear_to_polarbear"),
    (817, 511, "sportscar_to_convertible"),
    (323, 325, "monarch_to_sulphur"),
    (985, 986, "daisy_to_sunflower"),
    (980, 970, "volcano_to_alp"),
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def img_to_norm(img_01: torch.Tensor) -> torch.Tensor:
    """(B, 3, 256, 256) in [0, 1] -> ImageNet-normalized 224x224 for classifiers."""
    x = F.interpolate(img_01, size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def degrade_sr4x(img_01: torch.Tensor) -> torch.Tensor:
    """4x average-pool downsampling: (B, 3, 256, 256) -> (B, 3, 64, 64)."""
    return F.avg_pool2d(img_01, kernel_size=4, stride=4)


class DiTSteerer:
    def __init__(self, device: str = "cuda", K: int = 20, cfg_scale: float = 2.0):
        self.device = torch.device(device)
        self.K = K
        self.cfg_scale = cfg_scale

        dit_local = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp30_image_steering/cache/hf/hub/models--facebook--DiT-XL-2-256/snapshots/eab87f77abd5aef071a632f08807fbaab0b704d0"
        model_id = dit_local if os.path.isdir(dit_local) else "facebook/DiT-XL-2-256"
        pipe = DiTPipeline.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True)
        self.transformer = pipe.transformer.to(self.device).eval()
        self.vae = pipe.vae.to(self.device).eval()
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        for p in self.vae.parameters():
            p.requires_grad_(False)

        self.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
        self.scheduler.set_timesteps(K, device=self.device)
        self.timesteps = self.scheduler.timesteps.to(self.device)  # length K, descending
        self.alphas_cumprod = self.scheduler.alphas_cumprod.to(self.device, dtype=torch.float32)
        self.vae_scale = float(self.vae.config.scaling_factor)

        # Proxy scorer (ResNet-50) and independent held-out evaluator (ConvNeXt-Base)
        self.resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2).to(self.device).eval()
        self.convnext = tv_models.convnext_base(weights=tv_models.ConvNeXt_Base_Weights.IMAGENET1K_V1).to(self.device).eval()
        for m in (self.resnet, self.convnext):
            for p in m.parameters():
                p.requires_grad_(False)

    def _alpha_pair(self, j: int):
        t_j = int(self.timesteps[j].item())
        a_t = self.alphas_cumprod[t_j]
        if j + 1 < self.K:
            t_next = int(self.timesteps[j + 1].item())
            a_prev = self.alphas_cumprod[t_next]
        else:
            a_prev = torch.tensor(1.0, device=self.device, dtype=torch.float32)
        return t_j, a_t, a_prev

    def predict_eps(self, z: torch.Tensor, t_val: int, class_ids: torch.Tensor) -> torch.Tensor:
        """Predict CFG-combined noise eps in fp32 (using bf16 autocast for speed)."""
        B = z.shape[0]
        t_in = torch.full((B * 2,), t_val, device=self.device, dtype=torch.long)
        null_ids = torch.full_like(class_ids, 1000)
        z_in = torch.cat([z, z], dim=0)
        y_in = torch.cat([class_ids, null_ids], dim=0)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.transformer(z_in, timestep=t_in, class_labels=y_in).sample
        if out.shape[1] == 8:
            out = out[:, :4]
        eps_c, eps_u = out.float().chunk(2, dim=0)
        return eps_u + self.cfg_scale * (eps_c - eps_u)

    def ddim_step_from_z(self, z: torch.Tensor, j: int, class_ids: torch.Tensor):
        t_j, a_t, a_prev = self._alpha_pair(j)
        eps = self.predict_eps(z, t_j, class_ids)
        z0_hat = (z - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
        z_next = torch.sqrt(a_prev) * z0_hat + torch.sqrt(1.0 - a_prev) * eps
        return z_next, z0_hat, eps

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent z -> RGB in [0, 1], fp32."""
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            img = self.vae.decode(z / self.vae_scale).sample
        return ((img.float() + 1.0) * 0.5).clamp(0.0, 1.0)

    @torch.no_grad()
    def denoise_range(self, z: torch.Tensor, j_start: int, j_end: int, class_ids: torch.Tensor) -> torch.Tensor:
        for j in range(j_start, j_end):
            z, _, _ = self.ddim_step_from_z(z, j, class_ids)
        return z

    @torch.no_grad()
    def renoise_at_k(self, z_k: torch.Tensor, k: int, w: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        """Exact analogue of adsrl/sampler.py steered_ddim_sample: re-noise z0_hat at step k with w."""
        if k == 0:
            return w
        _, a_t, _ = self._alpha_pair(k)
        _, z0_hat, _ = self.ddim_step_from_z(z_k, k, class_ids)
        return torch.sqrt(a_t) * z0_hat + torch.sqrt(1.0 - a_t) * w

    @torch.no_grad()
    def eval_metrics(
        self,
        img_01: torch.Tensor,
        y_src: int,
        y_tgt: int | None = None,
        x_true: torch.Tensor | None = None,
        y_obs: torch.Tensor | None = None,
    ) -> dict[str, float]:
        x_in = img_to_norm(img_01)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            rn_logits = self.resnet(x_in).float()
            cn_logits = self.convnext(x_in).float()
        rn_probs = F.softmax(rn_logits, dim=-1)
        cn_probs = F.softmax(cn_logits, dim=-1)
        out = {
            "rn_src_prob": float(rn_probs[0, y_src].item()),
            "cn_src_prob": float(cn_probs[0, y_src].item()),
            "cn_max_prob": float(cn_probs[0].max().item()),
            "cn_top1": int(cn_logits[0].argmax().item()),
        }
        if y_tgt is not None:
            out["rn_tgt_prob"] = float(rn_probs[0, y_tgt].item())
            out["cn_tgt_prob"] = float(cn_probs[0, y_tgt].item())
            out["rn_tgt_hit"] = float(int(rn_logits[0].argmax().item()) == y_tgt)
            out["cn_tgt_hit"] = float(int(cn_logits[0].argmax().item()) == y_tgt)
            out["proxy_energy"] = float(-torch.log(rn_probs[0, y_tgt].clamp_min(1e-8)).item())
        if x_true is not None:
            mse = float(F.mse_loss(img_01, x_true).item())
            out["psnr"] = float(-10.0 * math.log10(max(mse, 1e-10)))
            out["mse"] = mse
        if y_obs is not None:
            out["obs_mse"] = float(F.mse_loss(degrade_sr4x(img_01), y_obs).item())
        return out

    @torch.no_grad()
    def convnext_features(self, img_01: torch.Tensor) -> torch.Tensor:
        x_in = img_to_norm(img_01)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feat = self.convnext.avgpool(self.convnext.features(x_in)).flatten(1).float()
        return feat

    def make_energy_fn(self, task: str, y_tgt: int | None = None, y_obs: torch.Tensor | None = None):
        if task == "redirect":
            assert y_tgt is not None
            def energy(img_01: torch.Tensor) -> torch.Tensor:
                logits = self.resnet(img_to_norm(img_01)).float()
                log_p = F.log_softmax(logits, dim=-1)[:, y_tgt]
                return -log_p  # (B,), lower = better
            return energy
        elif task == "sr4x":
            assert y_obs is not None
            def energy(img_01: torch.Tensor) -> torch.Tensor:
                pred = degrade_sr4x(img_01)
                return ((pred - y_obs) ** 2).mean(dim=(1, 2, 3))  # (B,), lower = better
            return energy
        elif task == "dual_warm":
            # Secondary style energy (warm golden-hour tint + contrast); hard constraint = preserve y_src on ConvNeXt
            def energy(img_01: torch.Tensor) -> torch.Tensor:
                warmth = img_01[:, 0].mean(dim=(1, 2)) - img_01[:, 2].mean(dim=(1, 2))
                contrast = img_01.flatten(1).std(dim=1)
                return -(warmth + 0.5 * contrast)  # (B,), lower = warmer & higher contrast
            return energy
        raise ValueError(task)

    def run_guidance(
        self,
        z0: torch.Tensor,
        class_ids: torch.Tensor,
        guide_steps: set[int],
        lam: float,
        energy_fn,
        clip_norm: float = 1.0,
    ) -> torch.Tensor:
        z = z0.clone()
        for j in range(self.K):
            if j not in guide_steps:
                with torch.no_grad():
                    z, _, _ = self.ddim_step_from_z(z, j, class_ids)
                continue

            z_req = z.detach().requires_grad_(True)

            def _step_energy(z_in):
                _, z0_hat, _ = self.ddim_step_from_z(z_in, j, class_ids)
                img_hat = self.decode(z0_hat)
                return energy_fn(img_hat).sum()

            loss = checkpoint(_step_energy, z_req, use_reentrant=False)
            g = torch.autograd.grad(loss, z_req)[0]
            # Unit-normalized gradient direction in latent space so lam = exact L2 step size across all tasks/steps
            g_norm = g.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-8)
            g_unit = g / g_norm

            with torch.no_grad():
                z_next, _, _ = self.ddim_step_from_z(z, j, class_ids)
                z = z_next - lam * g_unit
        return z.detach()

    def run_noise_opt(
        self,
        z_k: torch.Tensor,
        k: int,
        class_ids: torch.Tensor,
        energy_fn,
        bound_c: float = 1.0,
        opt_steps: int = 12,
        lr: float = 0.2,
        w_init: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Bounded noise optimization w = c * tanh(u) injected at step k (DNO/ReNO; inference-time DSRL analogue)."""
        with torch.no_grad():
            if k == 0:
                a_t = None
                z0_hat_k = None
            else:
                _, a_t, _ = self._alpha_pair(k)
                _, z0_hat_k, _ = self.ddim_step_from_z(z_k, k, class_ids)

            if w_init is None:
                # Must initialize on-manifold (N(0, I)), NOT zeros (zeros breaks DiT variance at k > 0)
                w_init = torch.randn_like(z_k)
            u_init = torch.atanh((w_init / bound_c).clamp(-0.95, 0.95))

        u = u_init.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([u], lr=lr)

        def _ddim_block(z_in, j_idx):
            z_next, _, _ = self.ddim_step_from_z(z_in, j_idx, class_ids)
            return z_next

        best_loss = float("inf")
        best_z = None

        for _ in range(opt_steps):
            opt.zero_grad()
            w = bound_c * torch.tanh(u)
            if k == 0:
                z = w
            else:
                z = torch.sqrt(a_t) * z0_hat_k + torch.sqrt(1.0 - a_t) * w
            for j in range(k, self.K):
                z = checkpoint(_ddim_block, z, j, use_reentrant=False)
            img = checkpoint(self.decode, z, use_reentrant=False)
            loss = energy_fn(img).sum()
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_z = z.detach().clone()
            loss.backward()
            opt.step()

        # Final eval after last step
        with torch.no_grad():
            w = bound_c * torch.tanh(u)
            z = w if k == 0 else torch.sqrt(a_t) * z0_hat_k + torch.sqrt(1.0 - a_t) * w
            z = self.denoise_range(z, k, self.K, class_ids)
            lv = float(energy_fn(self.decode(z)).sum().item())
            if lv < best_loss:
                best_z = z
        return best_z


def save_grid(images: list[tuple[str, torch.Tensor]], out_path: str):
    """Save a horizontal strip of (label, img_01 [1,3,256,256]) PNGs."""
    if not images:
        return
    arrs = []
    for _, t in images:
        arr = (t[0].detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        arrs.append(arr)
    strip = np.concatenate(arrs, axis=1)
    Image.fromarray(strip).save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["redirect", "sr4x", "dual_warm", "all"], default="all")
    ap.add_argument("--n_samples", type=int, default=16, help="Total images per task (cycled over 8 pairs)")
    ap.add_argument("--K", type=int, default=20)
    ap.add_argument("--cfg", type=float, default=2.0)
    ap.add_argument("--ks", default="0,2,4,6,8,10,12,14,16,18,19")
    ap.add_argument("--opt_ks", default="0,4,8,12,16,19")
    ap.add_argument("--bon_max_n", type=int, default=16)
    ap.add_argument("--auth_m", type=int, default=16)
    ap.add_argument("--opt_steps", type=int, default=12)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_samples = 2
        args.ks = "0,6,12,19"
        args.opt_ks = "0,8,19"
        args.bon_max_n = 4
        args.auth_m = 4
        args.opt_steps = 4

    ks = [int(x) for x in args.ks.split(",")]
    opt_ks = [int(x) for x in args.opt_ks.split(",")]
    bon_ns = [n for n in [2, 4, 8, 16] if n <= args.bon_max_n]

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "samples"), exist_ok=True)
    csv_path = os.path.join(args.out, "results.csv")
    auth_path = os.path.join(args.out, "authority.csv")

    fields = [
        "task", "sample_id", "pair", "y_src", "y_tgt", "method", "condition", "k",
        "rn_src_prob", "cn_src_prob", "rn_tgt_prob", "cn_tgt_prob", "rn_tgt_hit", "cn_tgt_hit",
        "cn_max_prob", "proxy_energy", "psnr", "mse", "obs_mse", "latent_disp", "elapsed_s",
    ]
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["task"], int(r["sample_id"]), r["method"], r["condition"]))
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    steerer = DiTSteerer(device="cuda", K=args.K, cfg_scale=args.cfg)
    t_global = time.time()

    def log_row(row: dict):
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writerow({k: row.get(k, "") for k in fields})

    # --- 1. Authority diagnostic (shared across tasks, on source classes) ---
    if not os.path.exists(auth_path):
        print(f"[authority] running M={args.auth_m} noises x {min(args.n_samples, 8)} images x {len(ks)} steps...")
        auth_rows = []
        n_auth = min(args.n_samples, 8)
        for sid in range(n_auth):
            y_src, _, pname = REDIRECT_PAIRS[sid % len(REDIRECT_PAIRS)]
            class_ids = torch.tensor([y_src], device=steerer.device, dtype=torch.long)
            gen = torch.Generator(device=steerer.device).manual_seed(1000 + sid)
            z0 = torch.randn((1, 4, 32, 32), generator=gen, device=steerer.device)
            # Precompute prefix latents z_0 .. z_{K-1}
            prefixes = [z0]
            z_cur = z0
            for j in range(args.K - 1):
                z_cur = steerer.denoise_range(z_cur, j, j + 1, class_ids)
                prefixes.append(z_cur)

            for k in ks:
                gen_w = torch.Generator(device=steerer.device).manual_seed(50000 + sid * 100 + k)
                ws = torch.randn((args.auth_m, 4, 32, 32), generator=gen_w, device=steerer.device)
                z_finals, img_finals, feat_finals = [], [], []
                for m_idx in range(0, args.auth_m, 4):
                    w_b = ws[m_idx:m_idx + 4]
                    b = w_b.shape[0]
                    c_b = class_ids.expand(b)
                    zk_b = prefixes[k].expand(b, -1, -1, -1)
                    z_in = steerer.renoise_at_k(zk_b, k, w_b, c_b)
                    z_out = steerer.denoise_range(z_in, k, args.K, c_b)
                    img_out = steerer.decode(z_out)
                    feat_out = steerer.convnext_features(img_out)
                    z_finals.append(z_out.cpu())
                    img_finals.append(img_out.cpu())
                    feat_finals.append(feat_out.cpu())
                zf = torch.cat(z_finals, dim=0)
                imf = torch.cat(img_finals, dim=0)
                ftf = torch.cat(feat_finals, dim=0)
                auth_rows.append({
                    "sample_id": sid, "pair": pname, "k": k,
                    "latent_std": float(zf.std(dim=0).mean().item()),
                    "pixel_std": float(imf.std(dim=0).mean().item()),
                    "feat_std": float(ftf.std(dim=0).mean().item()),
                })
        with open(auth_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["sample_id", "pair", "k", "latent_std", "pixel_std", "feat_std"])
            w.writeheader()
            w.writerows(auth_rows)
        print(f"[authority] done in {time.time() - t_global:.1f}s")

    tasks = ["redirect", "sr4x", "dual_warm"] if args.task == "all" else [args.task]

    for task in tasks:
        print(f"=== TASK: {task} (n_samples={args.n_samples}) ===")
        for sid in range(args.n_samples):
            y_src, y_tgt, pname = REDIRECT_PAIRS[sid % len(REDIRECT_PAIRS)]
            class_ids = torch.tensor([y_src], device=steerer.device, dtype=torch.long)

            # Base initial noise z0
            gen0 = torch.Generator(device=steerer.device).manual_seed(2000 + sid)
            z0 = torch.randn((1, 4, 32, 32), generator=gen0, device=steerer.device)

            # For sr4x, generate a DIFFERENT ground-truth image x_true of the same class
            x_true, y_obs = None, None
            if task == "sr4x":
                gen_gt = torch.Generator(device=steerer.device).manual_seed(9000 + sid)
                z_gt0 = torch.randn((1, 4, 32, 32), generator=gen_gt, device=steerer.device)
                z_gt = steerer.denoise_range(z_gt0, 0, args.K, class_ids)
                x_true = steerer.decode(z_gt)
                gen_n = torch.Generator(device=steerer.device).manual_seed(9500 + sid)
                y_obs = (degrade_sr4x(x_true) + 0.02 * torch.randn((1, 3, 64, 64), generator=gen_n, device=steerer.device)).clamp(0.0, 1.0)
                energy_fn = steerer.make_energy_fn("sr4x", y_obs=y_obs)
                eval_ytgt = None
            elif task == "dual_warm":
                energy_fn = steerer.make_energy_fn("dual_warm")
                eval_ytgt = None
            else:
                energy_fn = steerer.make_energy_fn("redirect", y_tgt=y_tgt)
                eval_ytgt = y_tgt

            # Precompute unsteered trajectory prefixes z_0 .. z_{K-1} and base final z_base
            prefixes = [z0]
            z_cur = z0
            for j in range(args.K - 1):
                z_cur = steerer.denoise_range(z_cur, j, j + 1, class_ids)
                prefixes.append(z_cur)
            z_base = steerer.denoise_range(prefixes[-1], args.K - 1, args.K, class_ids)
            img_base = steerer.decode(z_base)

            def record(method: str, cond: str, k_val: int, z_res: torch.Tensor, dt: float):
                img_res = steerer.decode(z_res)
                m = steerer.eval_metrics(img_res, y_src=y_src, y_tgt=eval_ytgt, x_true=x_true, y_obs=y_obs)
                if task == "dual_warm":
                    m["proxy_energy"] = float(energy_fn(img_res).item())
                ldisp = float((z_res - z_base).pow(2).mean().sqrt().item())
                m.update(dict(
                    task=task, sample_id=sid, pair=pname, y_src=y_src, y_tgt=y_tgt if task == "redirect" else "",
                    method=method, condition=cond, k=k_val, latent_disp=ldisp, elapsed_s=round(dt, 3),
                ))
                log_row(m)
                done.add((task, sid, method, cond))
                return img_res

            # 0. Base
            if (task, sid, "base", "base") not in done:
                record("base", "base", -1, z_base, 0.0)

            # 1 & 2. Re-noise control (r<k>) + Best-of-N (N in bon_ns)
            bon_sample_imgs = [("base", img_base)]
            for k in ks:
                need_renoise = (task, sid, "renoise", f"r{k}") not in done
                need_bon = any((task, sid, "best_of_n", f"b{k}:{n}") not in done for n in bon_ns)
                if not (need_renoise or need_bon):
                    continue
                t0 = time.time()
                gen_w = torch.Generator(device=steerer.device).manual_seed(30000 + sid * 100 + k)
                ws = torch.randn((args.bon_max_n, 4, 32, 32), generator=gen_w, device=steerer.device)
                cand_zs, cand_es = [], []
                for m_idx in range(0, args.bon_max_n, 4):
                    w_b = ws[m_idx:m_idx + 4]
                    b = w_b.shape[0]
                    c_b = class_ids.expand(b)
                    zk_b = prefixes[k].expand(b, -1, -1, -1)
                    z_in = steerer.renoise_at_k(zk_b, k, w_b, c_b)
                    z_out = steerer.denoise_range(z_in, k, args.K, c_b)
                    with torch.no_grad():
                        e_out = energy_fn(steerer.decode(z_out))
                    cand_zs.append(z_out)
                    cand_es.append(e_out)
                all_z = torch.cat(cand_zs, dim=0)
                all_e = torch.cat(cand_es, dim=0)
                dt = time.time() - t0
                if need_renoise:
                    record("renoise", f"r{k}", k, all_z[0:1], dt / args.bon_max_n)
                for n in bon_ns:
                    cond = f"b{k}:{n}"
                    if (task, sid, "best_of_n", cond) not in done:
                        best_i = int(all_e[:n].argmin().item())
                        img_b = record("best_of_n", cond, k, all_z[best_i:best_i + 1], dt * (n / args.bon_max_n))
                        if sid == 0 and n == bon_ns[-1] and k in (0, 4, 8, 12, 16, 19):
                            bon_sample_imgs.append((f"k{k}", img_b))

            if sid == 0 and len(bon_sample_imgs) > 1:
                save_grid(bon_sample_imgs, os.path.join(args.out, "samples", f"{task}_bon_s0.png"))

            # 3. Gradient guidance: single-step k (2 strengths, unit-normalized L2 step size in 4096D latent),
            #    4-step windows, DPS second-half (10-19), and all-steps (matched total L2 budget = 16.0)
            single_lams = [8.0, 16.0]
            guid_sample_imgs = [("base", img_base)]
            for lam in single_lams:
                for k in ks:
                    cond = f"g_k{k}_l{lam}"
                    if (task, sid, "guidance", cond) in done:
                        continue
                    t0 = time.time()
                    z_g = steerer.run_guidance(z0, class_ids, {k}, lam=lam, energy_fn=energy_fn)
                    img_g = record("guidance", cond, k, z_g, time.time() - t0)
                    if sid == 0 and lam == 16.0 and k in (0, 4, 8, 12, 16, 19):
                        guid_sample_imgs.append((f"k{k}", img_g))

            windows = [
                ("win_0_3", set(range(0, 4)), 4.0),       # 4 * 4.0 = 16.0
                ("win_4_7", set(range(4, 8)), 4.0),
                ("win_8_11", set(range(8, 12)), 4.0),
                ("win_12_15", set(range(12, 16)), 4.0),
                ("win_16_19", set(range(16, 20)), 4.0),
                ("win_10_19", set(range(10, 20)), 1.6),   # 10 * 1.6 = 16.0 (DPS second-half)
                ("all_0_19", set(range(0, 20)), 0.8),     # 20 * 0.8 = 16.0 (matched budget)
                ("all_0_19_strong", set(range(0, 20)), 1.6),
            ]
            for wname, wset, wlam in windows:
                if (task, sid, "guidance_win", wname) in done:
                    continue
                t0 = time.time()
                z_g = steerer.run_guidance(z0, class_ids, wset, lam=wlam, energy_fn=energy_fn)
                record("guidance_win", wname, min(wset), z_g, time.time() - t0)

            if sid == 0 and len(guid_sample_imgs) > 1:
                save_grid(guid_sample_imgs, os.path.join(args.out, "samples", f"{task}_guidance_s0.png"))

            # 4. Bounded noise optimization at step k (DNO/ReNO; c=1.0 and c=2.0)
            opt_sample_imgs = [("base", img_base)]
            for bound_c in ([1.0, 2.0] if not args.smoke else [2.0]):
                for k in opt_ks:
                    cond = f"opt_k{k}_c{bound_c}"
                    if (task, sid, "noise_opt", cond) in done:
                        continue
                    t0 = time.time()
                    gen_wi = torch.Generator(device=steerer.device).manual_seed(30000 + sid * 100 + k)
                    w_init = z0 if k == 0 else torch.randn((1, 4, 32, 32), generator=gen_wi, device=steerer.device)
                    z_o = steerer.run_noise_opt(
                        prefixes[k], k, class_ids, energy_fn=energy_fn,
                        bound_c=bound_c, opt_steps=args.opt_steps, lr=0.15, w_init=w_init,
                    )
                    img_o = record("noise_opt", cond, k, z_o, time.time() - t0)
                    if sid == 0 and bound_c == 2.0:
                        opt_sample_imgs.append((f"k{k}", img_o))

            if sid == 0 and len(opt_sample_imgs) > 1:
                save_grid(opt_sample_imgs, os.path.join(args.out, "samples", f"{task}_noiseopt_s0.png"))

            print(f"[{task}] sample {sid + 1}/{args.n_samples} ({pname}) done | elapsed {time.time() - t_global:.1f}s", flush=True)

    print(f"ALL DONE in {time.time() - t_global:.1f}s -> {csv_path}")


if __name__ == "__main__":
    main()
