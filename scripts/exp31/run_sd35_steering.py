"""exp31: Steering timing on a modern photorealistic flow-matching T2I model (SD3.5-Medium, 512x512, K=20 Euler).

Preserves all exp30 (DiT-XL-2-256) results untouched; writes strictly to OUT dir.
Evaluates:
  - authority   : latent / pixel / ConvNeXt std vs k + cross-prompt R2_noise invariance
  - sr4x        : 4x super-resolution (512x512 from noisy 128x128 y_obs) — saves GT + y_obs + k-strip!
  - redirect    : semantic redirect (ResNet-50 proxy -> held-out ConvNeXt-Base oracle)
  - dual_warm   : dual objective (maximize warm golden-hour lighting while preserving subject class)

Methods: base, renoise, best_of_n (N=8), guidance (single-step k & 4-step windows & all-steps),
         and on-manifold bounded noise optimization (noise_opt).
Requeue-safe: skips completed (task, method, condition, sample_id) rows.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tv_models
from diffusers import StableDiffusion3Pipeline
from PIL import Image
from torch.utils.checkpoint import checkpoint

# 8 photorealistic prompts paired with ImageNet (src_cls, tgt_cls, short_name)
PROMPTS = [
    ("A crisp DSLR photograph of a golden retriever sitting in a sunlit park, natural lighting", 207, 208, "golden_to_labrador"),
    ("A sharp studio photograph of a tabby cat sitting on a wooden table, soft daylight", 281, 283, "tabby_to_persian"),
    ("A wildlife photograph of a red fox standing in a forest clearing, natural light", 277, 279, "redfox_to_arcticfox"),
    ("A wildlife photograph of a brown bear standing by a river, sharp focus", 294, 296, "brownbear_to_polarbear"),
    ("A crisp photograph of a red sports car parked on a coastal road, daylight", 817, 511, "sportscar_to_convertible"),
    ("A macro nature photograph of a monarch butterfly resting on a flower, sharp detail", 323, 325, "monarch_to_sulphur"),
    ("A crisp botanical photograph of a white daisy blooming in a garden, natural light", 985, 986, "daisy_to_sunflower"),
    ("A scenic landscape photograph of a volcano under a clear blue sky, sharp focus", 980, 970, "volcano_to_alp"),
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def img_to_norm(img_01: torch.Tensor) -> torch.Tensor:
    x = F.interpolate(img_01, size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def degrade_sr4x(img_01: torch.Tensor) -> torch.Tensor:
    """4x average-pool downsampling: (B, 3, 512, 512) -> (B, 3, 128, 128)."""
    return F.avg_pool2d(img_01, kernel_size=4, stride=4)


class SD35Steerer:
    def __init__(self, model_dir: str, device: str = "cuda", K: int = 20, cfg_scale: float = 4.5, res: int = 512):
        self.device = torch.device(device)
        self.K = K
        self.cfg_scale = cfg_scale
        self.res = res
        self.lat_h = res // 8
        self.lat_c = 16

        pipe = StableDiffusion3Pipeline.from_pretrained(
            model_dir,
            text_encoder_3=None,
            tokenizer_3=None,
            torch_dtype=torch.bfloat16,
            local_files_only=True,
        )
        self.pipe = pipe.to(self.device, dtype=torch.bfloat16)
        self.transformer = self.pipe.transformer.eval()
        self.vae = self.pipe.vae.eval()
        self.scheduler = self.pipe.scheduler
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        for p in self.vae.parameters():
            p.requires_grad_(False)

        self.scheduler.set_timesteps(K, device=self.device)
        self.sigmas = self.scheduler.sigmas.to(self.device, dtype=torch.float32)  # length K+1, 1.0 -> 0.0
        self.timesteps = self.scheduler.timesteps.to(self.device)  # length K

        self.vae_scale = float(self.vae.config.scaling_factor)
        self.vae_shift = float(getattr(self.vae.config, "shift_factor", 0.0) or 0.0)

        self.resnet = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V2).to(self.device).eval()
        self.convnext = tv_models.convnext_base(weights=tv_models.ConvNeXt_Base_Weights.IMAGENET1K_V1).to(self.device).eval()
        for m in (self.resnet, self.convnext):
            for p in m.parameters():
                p.requires_grad_(False)

        self._prompt_cache = {}

    @torch.no_grad()
    def encode_prompt(self, prompt: str):
        if prompt in self._prompt_cache:
            return self._prompt_cache[prompt]
        pe, npe, ppe, nppe = self.pipe.encode_prompt(
            prompt=prompt,
            prompt_2=prompt,
            prompt_3=None,
            negative_prompt="",
            negative_prompt_2="",
            negative_prompt_3=None,
            do_classifier_free_guidance=True,
            device=self.device,
        )
        out = (pe.to(torch.bfloat16), npe.to(torch.bfloat16), ppe.to(torch.bfloat16), nppe.to(torch.bfloat16))
        self._prompt_cache[prompt] = out
        return out

    def predict_velocity(self, z: torch.Tensor, step_idx: int, prompt_pack) -> torch.Tensor:
        pe, npe, ppe, nppe = prompt_pack
        B = z.shape[0]
        t_val = self.timesteps[step_idx]
        t_b = t_val.expand(2 * B)
        z_in = torch.cat([z, z], dim=0).to(torch.bfloat16)
        enc = torch.cat([npe.expand(B, -1, -1), pe.expand(B, -1, -1)], dim=0)
        pool = torch.cat([nppe.expand(B, -1), ppe.expand(B, -1)], dim=0)
        v_pred = self.transformer(
            hidden_states=z_in,
            timestep=t_b,
            encoder_hidden_states=enc,
            pooled_projections=pool,
            return_dict=False,
        )[0].float()
        v_uncond, v_cond = v_pred.chunk(2, dim=0)
        return v_uncond + self.cfg_scale * (v_cond - v_uncond)

    def flow_step(self, z: torch.Tensor, step_idx: int, prompt_pack):
        sigma = self.sigmas[step_idx]
        sigma_next = self.sigmas[step_idx + 1]
        v = self.predict_velocity(z, step_idx, prompt_pack)
        z0_hat = z - sigma * v
        z_next = z + (sigma_next - sigma) * v
        return z_next, z0_hat

    def denoise_range(self, z: torch.Tensor, start_k: int, end_k: int, prompt_pack) -> torch.Tensor:
        for j in range(start_k, end_k):
            z, _ = self.flow_step(z, j, prompt_pack)
        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        z_in = (z / self.vae_scale + self.vae_shift).to(torch.bfloat16)
        img = self.vae.decode(z_in, return_dict=False)[0].float()
        return ((img + 1.0) * 0.5).clamp(0.0, 1.0)

    def renoise_at_k(self, z_k: torch.Tensor, k: int, w: torch.Tensor, prompt_pack) -> torch.Tensor:
        if k == 0:
            return w
        sigma_k = self.sigmas[k]
        with torch.no_grad():
            _, z0_hat = self.flow_step(z_k, k, prompt_pack)
        return (1.0 - sigma_k) * z0_hat + sigma_k * w

    def make_energy_fn(self, task: str, y_tgt: int | None = None, y_obs: torch.Tensor | None = None):
        if task == "redirect":
            def energy(img):
                logits = self.resnet(img_to_norm(img))
                return -F.log_softmax(logits, dim=-1)[:, y_tgt]
            return energy
        elif task == "sr4x":
            def energy(img):
                pred = degrade_sr4x(img)
                return ((pred - y_obs) ** 2).mean(dim=(1, 2, 3))
            return energy
        elif task == "dual_warm":
            def energy(img):
                # Minimize -(R - B) => maximize warm golden-hour tone
                return -(img[:, 0].mean(dim=(1, 2)) - img[:, 2].mean(dim=(1, 2)))
            return energy
        raise ValueError(task)

    @torch.no_grad()
    def eval_metrics(self, img: torch.Tensor, y_src: int, y_tgt: int | None = None,
                     x_true: torch.Tensor | None = None, y_obs: torch.Tensor | None = None) -> dict:
        cn_logits = self.convnext(img_to_norm(img))
        cn_probs = F.softmax(cn_logits, dim=-1)
        out = {
            "cn_src_prob": float(cn_probs[0, y_src].item()),
            "cn_max_prob": float(cn_probs[0].max().item()),
            "warmth": float((img[0, 0].mean() - img[0, 2].mean()).item()),
        }
        if y_tgt is not None:
            rn_probs = F.softmax(self.resnet(img_to_norm(img)), dim=-1)
            out["rn_tgt_prob"] = float(rn_probs[0, y_tgt].item())
            out["cn_tgt_prob"] = float(cn_probs[0, y_tgt].item())
            out["cn_tgt_hit"] = int(cn_logits[0].argmax().item() == y_tgt)
        if x_true is not None:
            mse = float(((img - x_true) ** 2).mean().item())
            out["psnr"] = float(-10.0 * math.log10(max(mse, 1e-10)))
            out["obs_mse"] = float(((degrade_sr4x(img) - y_obs) ** 2).mean().item())
        return out

    def run_guidance(self, z0: torch.Tensor, prompt_pack, energy_fn, guide_steps: list[int], total_lam: float) -> torch.Tensor:
        """Unit-normalized L2 gradient guidance through flow endpoint z0_hat at specified steps."""
        step_lam = total_lam / max(len(guide_steps), 1)
        gset = set(guide_steps)
        z = z0.clone()
        for j in range(self.K):
            if j in gset:
                z_req = z.detach().requires_grad_(True)
                _, z0_hat = checkpoint(lambda x: self.flow_step(x, j, prompt_pack), z_req, use_reentrant=False)
                img_hat = checkpoint(self.decode, z0_hat, use_reentrant=False)
                loss = energy_fn(img_hat).sum()
                g = torch.autograd.grad(loss, z_req)[0]
                g_norm = g.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-8)
                z = (z_req.detach() - step_lam * (g / g_norm)).detach()
            with torch.no_grad():
                z, _ = self.flow_step(z, j, prompt_pack)
        return z

    def run_noise_opt(self, z_k: torch.Tensor, k: int, prompt_pack, energy_fn,
                      bound_c: float = 1.5, opt_steps: int = 8, lr: float = 0.25, w_base: torch.Tensor = None) -> torch.Tensor:
        """On-manifold variance-preserving bounded noise optimization at step k:
        w_eff = (w_base + c * tanh(u)) normalized to match N(0, I) RMS.
        """
        sigma_k = self.sigmas[k]
        with torch.no_grad():
            z0_hat_k = None if k == 0 else self.flow_step(z_k, k, prompt_pack)[1]
            if w_base is None:
                w_base = torch.randn_like(z_k)

        u = torch.zeros_like(w_base, requires_grad=True)
        opt = torch.optim.Adam([u], lr=lr)

        def _flow_blk(z_in, j_idx):
            return self.flow_step(z_in, j_idx, prompt_pack)[0]

        best_loss = float("inf")
        best_z = None
        for _ in range(opt_steps):
            opt.zero_grad()
            w_raw = w_base + bound_c * torch.tanh(u)
            w_rms = w_raw.flatten(1).pow(2).mean(dim=1).sqrt().view(-1, 1, 1, 1).clamp_min(1e-6)
            w = w_raw / w_rms
            z = w if k == 0 else (1.0 - sigma_k) * z0_hat_k + sigma_k * w
            for j in range(k, self.K):
                z = checkpoint(_flow_blk, z, j, use_reentrant=False)
            img = checkpoint(self.decode, z, use_reentrant=False)
            loss = energy_fn(img).sum()
            lv = float(loss.item())
            if lv < best_loss:
                best_loss = lv
                best_z = z.detach().clone()
            loss.backward()
            opt.step()

        with torch.no_grad():
            w_raw = w_base + bound_c * torch.tanh(u)
            w_rms = w_raw.flatten(1).pow(2).mean(dim=1).sqrt().view(-1, 1, 1, 1).clamp_min(1e-6)
            w = w_raw / w_rms
            z = w if k == 0 else (1.0 - sigma_k) * z0_hat_k + sigma_k * w
            z = self.denoise_range(z, k, self.K, prompt_pack)
            lv = float(energy_fn(self.decode(z)).sum().item())
            if lv < best_loss:
                best_z = z
        return best_z


def save_annotated_strip(tiles: list[np.ndarray], top_labels: list[str], bot_labels: list[str],
                         title: str, subtitle: str, out_path: str, ref_count: int = 1):
    n = len(tiles)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 4.3))
    for i, ax in enumerate(axes):
        ax.imshow(tiles[i])
        ax.set_title(top_labels[i], fontsize=10, fontweight="bold", pad=5)
        ax.set_xlabel(bot_labels[i], fontsize=8.8, labelpad=6, family="monospace")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor("#1b4f72" if i < ref_count else "#cccccc")
            sp.set_linewidth(2.2 if i < ref_count else 0.8)
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.98)
    fig.text(0.5, 0.905, subtitle, ha="center", fontsize=9.5, color="#333333")
    plt.tight_layout(rect=[0, 0.04, 1, 0.86])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


def to_u8(img_t: torch.Tensor) -> np.ndarray:
    return (img_t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="/n/netscratch/qianqian_lab/Lab/mgjacob/exp31_sd35_steering/sd35_medium")
    ap.add_argument("--out", required=True)
    ap.add_argument("--task", choices=["sr4x", "redirect", "dual_warm", "authority"], required=True)
    ap.add_argument("--n_samples", type=int, default=16)
    ap.add_argument("--save_strips", type=int, default=2)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    steerer = SD35Steerer(model_dir=args.model_dir, device="cuda", K=20, cfg_scale=4.5, res=512)

    if args.task == "authority":
        # Measure authority(k) and cross-prompt R2_noise invariance
        ks = [0, 4, 8, 12, 16, 19]
        n_noises = 8
        lat_groups, pix_groups, cn_groups = [], [], []
        auth_lat = {k: [] for k in ks}
        auth_pix = {k: [] for k in ks}
        for pi, (prompt, y_src, _, pname) in enumerate(PROMPTS):
            pp = steerer.encode_prompt(prompt)
            gen0 = torch.Generator(device="cuda").manual_seed(5000 + pi)
            z0 = torch.randn((1, 16, 64, 64), generator=gen0, device="cuda")
            prefixes = [z0]
            zc = z0
            with torch.no_grad():
                for j in range(19):
                    zc, _ = steerer.flow_step(zc, j, pp)
                    prefixes.append(zc)
            for k in ks:
                genw = torch.Generator(device="cuda").manual_seed(6000 + pi * 100 + k)
                ws = torch.randn((n_noises, 16, 64, 64), generator=genw, device="cuda")
                with torch.no_grad():
                    zk_rep = prefixes[k].expand(n_noises, -1, -1, -1)
                    z_st = steerer.renoise_at_k(zk_rep, k, ws, pp)
                    z_end = steerer.denoise_range(z_st, k, 20, pp)
                    imgs = steerer.decode(z_end)
                auth_lat[k].append(float(z_end.float().std(dim=0).mean().item()))
                auth_pix[k].append(float(imgs.float().std(dim=0).mean().item()))
                if k == 0:
                    lat_groups.append(z_end.float().cpu().numpy().reshape(n_noises, -1).astype(np.float64))
                    pix_ds = F.avg_pool2d(imgs, 4)
                    pix_groups.append(pix_ds.float().cpu().numpy().reshape(n_noises, -1).astype(np.float64))
                    with torch.no_grad():
                        feats = steerer.convnext.avgpool(steerer.convnext.features(img_to_norm(imgs))).flatten(1)
                    cn_groups.append(feats.float().cpu().numpy().reshape(n_noises, -1).astype(np.float64))
            print(f"[authority] prompt {pi+1}/{len(PROMPTS)} done", flush=True)

        def r2(groups):
            means = np.stack([g.mean(0) for g in groups], 0)
            w = float(np.mean([g.var(0, ddof=1).sum() for g in groups]))
            b = float(means.var(0, ddof=1).sum())
            return dict(r2_noise=w / (w + b), invariance=b / (w + b))

        summary = {
            "authority_lat": {str(k): float(np.mean(auth_lat[k])) for k in ks},
            "authority_pix": {str(k): float(np.mean(auth_pix[k])) for k in ks},
            "r2_latent": r2(lat_groups),
            "r2_pixel": r2(pix_groups),
            "r2_convnext": r2(cn_groups),
        }
        with open(os.path.join(args.out, "sd35_authority.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print("AUTHORITY DONE:", json.dumps(summary, indent=2), flush=True)
        return

    csv_path = os.path.join(args.out, "results.csv")
    fields = ["task", "sample_id", "pair", "method", "condition", "k",
              "rn_tgt_prob", "cn_tgt_prob", "cn_tgt_hit", "cn_src_prob", "cn_max_prob",
              "psnr", "obs_mse", "warmth", "elapsed_s"]
    done = set()
    if os.path.exists(csv_path):
        with open(csv_path, newline="") as f:
            for r in csv.DictReader(f):
                done.add((r["task"], r["method"], r["condition"], int(r["sample_id"])))
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    def log_row(sid, pname, method, cond, k, m, dt):
        row = dict(
            task=args.task, sample_id=sid, pair=pname, method=method, condition=cond, k=k,
            rn_tgt_prob=m.get("rn_tgt_prob", ""), cn_tgt_prob=m.get("cn_tgt_prob", ""),
            cn_tgt_hit=m.get("cn_tgt_hit", ""), cn_src_prob=m.get("cn_src_prob", ""),
            cn_max_prob=m.get("cn_max_prob", ""), psnr=m.get("psnr", ""),
            obs_mse=m.get("obs_mse", ""), warmth=m.get("warmth", ""), elapsed_s=round(dt, 2),
        )
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        done.add((args.task, method, cond, sid))

    ks = [0, 4, 8, 12, 16, 19]
    t_start = time.time()

    for sid in range(args.n_samples):
        prompt, y_src, y_tgt, pname = PROMPTS[sid % len(PROMPTS)]
        pp = steerer.encode_prompt(prompt)
        gen0 = torch.Generator(device="cuda").manual_seed(2000 + sid)
        z0 = torch.randn((1, 16, 64, 64), generator=gen0, device="cuda")

        x_true, y_obs = None, None
        if args.task == "sr4x":
            gen_gt = torch.Generator(device="cuda").manual_seed(9000 + sid)
            with torch.no_grad():
                z_gt = steerer.denoise_range(torch.randn((1, 16, 64, 64), generator=gen_gt, device="cuda"), 0, 20, pp)
                x_true = steerer.decode(z_gt)
            gen_n = torch.Generator(device="cuda").manual_seed(9500 + sid)
            y_obs = (degrade_sr4x(x_true) + 0.02 * torch.randn((1, 3, 128, 128), generator=gen_n, device="cuda")).clamp(0, 1)
            energy_fn = steerer.make_energy_fn("sr4x", y_obs=y_obs)
            eval_ytgt = None
        elif args.task == "redirect":
            energy_fn = steerer.make_energy_fn("redirect", y_tgt=y_tgt)
            eval_ytgt = y_tgt
        else:
            energy_fn = steerer.make_energy_fn("dual_warm")
            eval_ytgt = None

        # Precompute base trajectory prefixes
        prefixes = [z0]
        zc = z0
        with torch.no_grad():
            for j in range(20):
                zc, _ = steerer.flow_step(zc, j, pp)
                prefixes.append(zc)
            img_base = steerer.decode(prefixes[20])
            m_base = steerer.eval_metrics(img_base, y_src=y_src, y_tgt=eval_ytgt, x_true=x_true, y_obs=y_obs)

        if (args.task, "base", "base", sid) not in done:
            log_row(sid, pname, "base", "base", -1, m_base, 0.0)

        # 1. Single-step & window guidance
        g_lam = 40.0 if args.task != "dual_warm" else 35.0
        g_strip_tiles, g_strip_top, g_strip_bot = [], [], []
        if sid < args.save_strips:
            if args.task == "sr4x":
                y_up = F.interpolate(y_obs, size=(512, 512), mode="nearest")
                g_strip_tiles.extend([to_u8(x_true), to_u8(y_up), to_u8(img_base)])
                g_strip_top.extend(["Ground Truth\n(512×512)", "Measurement y_obs\n(128×128 noisy)", "Base\n(unsteered)"])
                g_strip_bot.extend(["Unseen target", "σ = 0.02 noise", f"PSNR:  {m_base['psnr']:5.2f} dB\nObsMSE:{m_base['obs_mse']:.4f}"])
            else:
                g_strip_tiles.append(to_u8(img_base))
                g_strip_top.append("Base\n(unsteered)")
                if args.task == "redirect":
                    g_strip_bot.append(f"Proxy RN: {m_base['rn_tgt_prob']*100:4.1f}%\nTrue  CN: {m_base['cn_tgt_prob']*100:4.1f}%\nSrc   CN: {m_base['cn_src_prob']*100:4.1f}%")
                else:
                    g_strip_bot.append(f"Warmth: {m_base['warmth']:+.3f}\nClass:  {m_base['cn_src_prob']*100:4.1f}%")

        for k in ks:
            cond = f"g1_k{k}_l{int(g_lam)}"
            if (args.task, "guidance", cond, sid) not in done or sid < args.save_strips:
                t0 = time.time()
                z_g = steerer.run_guidance(z0, pp, energy_fn, [k], g_lam)
                with torch.no_grad():
                    img_g = steerer.decode(z_g)
                m = steerer.eval_metrics(img_g, y_src=y_src, y_tgt=eval_ytgt, x_true=x_true, y_obs=y_obs)
                if (args.task, "guidance", cond, sid) not in done:
                    log_row(sid, pname, "guidance", cond, k, m, time.time() - t0)
                if sid < args.save_strips:
                    g_strip_tiles.append(to_u8(img_g))
                    g_strip_top.append(f"k = {k}")
                    if args.task == "sr4x":
                        g_strip_bot.append(f"PSNR:  {m['psnr']:5.2f} dB\nObsMSE:{m['obs_mse']:.4f}")
                    elif args.task == "redirect":
                        g_strip_bot.append(f"Proxy RN: {m['rn_tgt_prob']*100:4.1f}%\nTrue  CN: {m['cn_tgt_prob']*100:4.1f}%\nSrc   CN: {m['cn_src_prob']*100:4.1f}%")
                    else:
                        g_strip_bot.append(f"Warmth: {m['warmth']:+.3f}\nClass:  {m['cn_src_prob']*100:4.1f}%")

        if sid < args.save_strips:
            sub = (
                "Objective: min ‖AvgPool4×(x) − y_obs‖² (128×128 noisy measurement) | PSNR vs unseen 512×512 GT" if args.task == "sr4x"
                else f"Prompt: {pname} | Objective: min −log p_ResNet50(target | x) | Eval: ConvNeXt-Base" if args.task == "redirect"
                else "Objective: max Warmth = mean(R − B) while keeping subject intact (ConvNeXt Class)"
            )
            save_annotated_strip(
                g_strip_tiles, g_strip_top, g_strip_bot,
                f"SD3.5-Medium (512×512) — {args.task} ({pname}): Single-Step Guidance across k",
                sub, os.path.join(args.out, "strips", f"{args.task}_guidance_s{sid}.png"),
                ref_count=3 if args.task == "sr4x" else 1,
            )

        # Window guidance (budget-matched total_lam = g_lam * 2)
        for wname, wsteps in [("win_0_3", [0,1,2,3]), ("win_4_7", [4,5,6,7]), ("win_8_11", [8,9,10,11]),
                              ("win_12_15", [12,13,14,15]), ("win_16_19", [16,17,18,19]),
                              ("win_10_19", list(range(10, 20))), ("all_0_19", list(range(20)))]:
            if (args.task, "guidance_win", wname, sid) not in done:
                t0 = time.time()
                z_w = steerer.run_guidance(z0, pp, energy_fn, wsteps, g_lam * 2.0)
                with torch.no_grad():
                    img_w = steerer.decode(z_w)
                m = steerer.eval_metrics(img_w, y_src=y_src, y_tgt=eval_ytgt, x_true=x_true, y_obs=y_obs)
                log_row(sid, pname, "guidance_win", wname, wsteps[0], m, time.time() - t0)

        # 2. On-manifold bounded noise optimization (c = 1.5)
        n_strip_tiles, n_strip_top, n_strip_bot = [], [], []
        if sid < args.save_strips:
            if args.task == "sr4x":
                y_up = F.interpolate(y_obs, size=(512, 512), mode="nearest")
                n_strip_tiles.extend([to_u8(x_true), to_u8(y_up), to_u8(img_base)])
                n_strip_top.extend(["Ground Truth\n(512×512)", "Measurement y_obs\n(128×128 noisy)", "Base\n(unsteered)"])
                n_strip_bot.extend(["Unseen target", "σ = 0.02 noise", f"PSNR:  {m_base['psnr']:5.2f} dB\nObsMSE:{m_base['obs_mse']:.4f}"])
            else:
                n_strip_tiles.append(to_u8(img_base))
                n_strip_top.append("Base\n(unsteered)")
                if args.task == "redirect":
                    n_strip_bot.append(f"Proxy RN: {m_base['rn_tgt_prob']*100:4.1f}%\nTrue  CN: {m_base['cn_tgt_prob']*100:4.1f}%\nSrc   CN: {m_base['cn_src_prob']*100:4.1f}%")
                else:
                    n_strip_bot.append(f"Warmth: {m_base['warmth']:+.3f}\nClass:  {m_base['cn_src_prob']*100:4.1f}%")

        for k in ks:
            cond = f"opt_k{k}_c0.8"
            if (args.task, "noise_opt", cond, sid) not in done or sid < args.save_strips:
                t0 = time.time()
                genw = torch.Generator(device="cuda").manual_seed(30000 + sid * 100 + k)
                w_base = z0 if k == 0 else torch.randn((1, 16, 64, 64), generator=genw, device="cuda")
                z_o = steerer.run_noise_opt(prefixes[k], k, pp, energy_fn, bound_c=0.8, opt_steps=10, lr=0.08, w_base=w_base)
                with torch.no_grad():
                    img_o = steerer.decode(z_o)
                m = steerer.eval_metrics(img_o, y_src=y_src, y_tgt=eval_ytgt, x_true=x_true, y_obs=y_obs)
                if (args.task, "noise_opt", cond, sid) not in done:
                    log_row(sid, pname, "noise_opt", cond, k, m, time.time() - t0)
                if sid < args.save_strips:
                    n_strip_tiles.append(to_u8(img_o))
                    n_strip_top.append(f"k = {k}")
                    if args.task == "sr4x":
                        n_strip_bot.append(f"PSNR:  {m['psnr']:5.2f} dB\nObsMSE:{m['obs_mse']:.4f}")
                    elif args.task == "redirect":
                        n_strip_bot.append(f"Proxy RN: {m['rn_tgt_prob']*100:4.1f}%\nTrue  CN: {m['cn_tgt_prob']*100:4.1f}%\nSrc   CN: {m['cn_src_prob']*100:4.1f}%")
                    else:
                        n_strip_bot.append(f"Warmth: {m['warmth']:+.3f}\nClass:  {m['cn_src_prob']*100:4.1f}%")

        if sid < args.save_strips:
            sub = (
                "Objective: min ‖AvgPool4×(x) − y_obs‖² (128×128 noisy measurement) | PSNR vs unseen 512×512 GT" if args.task == "sr4x"
                else f"Prompt: {pname} | Objective: min −log p_ResNet50(target | x) | Eval: ConvNeXt-Base" if args.task == "redirect"
                else "Objective: max Warmth = mean(R − B) while keeping subject intact (ConvNeXt Class)"
            )
            save_annotated_strip(
                n_strip_tiles, n_strip_top, n_strip_bot,
                f"SD3.5-Medium (512×512) — {args.task} ({pname}): Bounded Noise Opt (c = 0.8) across k",
                sub, os.path.join(args.out, "strips", f"{args.task}_noiseopt_s{sid}.png"),
                ref_count=3 if args.task == "sr4x" else 1,
            )

        # 3. Best-of-N (N = 8)
        for k in ks:
            cond = f"b{k}_N8"
            if (args.task, "best_of_n", cond, sid) not in done:
                t0 = time.time()
                genb = torch.Generator(device="cuda").manual_seed(40000 + sid * 100 + k)
                ws = torch.randn((8, 16, 64, 64), generator=genb, device="cuda")
                with torch.no_grad():
                    zk_rep = prefixes[k].expand(8, -1, -1, -1)
                    z_st = steerer.renoise_at_k(zk_rep, k, ws, pp)
                    z_end = steerer.denoise_range(z_st, k, 20, pp)
                    imgs = steerer.decode(z_end)
                    es = energy_fn(imgs)
                    best_i = int(es.argmin().item())
                    m = steerer.eval_metrics(imgs[best_i:best_i+1], y_src=y_src, y_tgt=eval_ytgt, x_true=x_true, y_obs=y_obs)
                log_row(sid, pname, "best_of_n", cond, k, m, time.time() - t0)

        print(f"[{args.task}] sample {sid+1}/{args.n_samples} ({pname}) done | elapsed {time.time()-t_start:.1f}s", flush=True)

    print(f"DONE {args.task} -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
