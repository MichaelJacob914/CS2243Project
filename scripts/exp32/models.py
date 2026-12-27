"""exp32 model adapters: one interface over the exp30 DiT-XL/2 and exp31 SD3.5-Medium samplers (loaders unchanged)
and the pixel-space ADM ImageNet-256 models (class-conditional and unconditional).

    m.K, m.shape                        steps, latent shape (C, H, W)
    m.cond(item)                        conditioning for an item (SD3.5: prompt string; DiT: ImageNet class id)
    m.step(z, j, c) -> (z_next, x0_hat) one sampler step j (generation order, 0 = from pure noise) and its clean estimate
    m.renoise(z_j, j, w, c)             exp29/30 re-noising: x0_hat at step j mixed with fresh noise w at step j's level
    m.decode(z) -> image in [0, 1]
    m.convnext                          ImageNet ConvNeXt-Base (class preservation metric)
"""
from __future__ import annotations

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ADM_WEIGHTS = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp32_image_bench/weights/adm"
sys.path.insert(0, os.path.join(HERE, "..", "exp30"))
sys.path.insert(0, os.path.join(HERE, "..", "exp31"))


class SD35:
    """SD3.5-Medium, 512 px, K = 20 Euler (rectified flow), CFG 4.5, T5 dropped (exp31 settings)."""
    name = "sd35"

    def __init__(self, device="cuda", K=20, res=512, cfg=4.5, shift=None):
        from run_sd35_steering import SD35Steerer
        self.s = SD35Steerer(model_dir="/n/netscratch/qianqian_lab/Lab/mgjacob/exp31_sd35_steering/sd35_medium",
                             device=device, K=K, cfg_scale=cfg, res=res)
        if shift is not None and float(shift) != float(self.s.scheduler.config.shift):
            # The flow-matching timestep schedule: sigma = shift * u / (1 + (shift - 1) * u) over the K linearly
            # spaced u. Re-derived here, in exp32's wrapper, so exp31's steerer stays as it was released.
            self.s.scheduler.config.shift = float(shift)
            self.s.scheduler.set_timesteps(K, device=self.s.device)
            self.s.sigmas = self.s.scheduler.sigmas.to(self.s.device, dtype=torch.float32)
            self.s.timesteps = self.s.scheduler.timesteps.to(self.s.device)
        self.shift = float(self.s.scheduler.config.shift)
        self.K, self.shape, self.convnext = K, (16, res // 8, res // 8), self.s.convnext

    def cond(self, prompt: str):
        return self.s.encode_prompt(prompt)

    def step(self, z, j, c):
        return self.s.flow_step(z, j, c)

    def renoise(self, z_j, j, w, c):
        return self.s.renoise_at_k(z_j, j, w, c)

    def decode(self, z):
        return self.s.decode(z)


class DiT:
    """DiT-XL/2 256 px, K = 20 DDIM (eta 0), CFG 2.0 (exp30 settings); class-conditional."""
    name = "dit"

    def __init__(self, device="cuda", K=20, cfg=2.0):
        from run_image_steering import DiTSteerer
        self.s = DiTSteerer(device=device, K=K, cfg_scale=cfg)
        self.K, self.shape, self.convnext = K, (4, 32, 32), self.s.convnext
        self.device = device

    def cond(self, class_id: int):
        return int(class_id)

    def _ids(self, z, c):
        return torch.full((z.shape[0],), c, device=z.device, dtype=torch.long)

    def step(self, z, j, c):
        z_next, x0_hat, _ = self.s.ddim_step_from_z(z, j, self._ids(z, c))
        return z_next, x0_hat

    def renoise(self, z_j, j, w, c):
        """As exp30 DiTSteerer.renoise_at_k, but differentiable in w (noise optimization needs the gradient)."""
        _, a_t, _ = self.s._alpha_pair(j)
        with torch.no_grad():
            x0_hat = self.step(z_j, j, c)[1]
        return torch.sqrt(a_t) * x0_hat + torch.sqrt(1.0 - a_t) * w

    def decode(self, z):
        return self.s.decode(z)


class ADM:
    """Pixel-space ADM ImageNet 256 (Dhariwal & Nichol 2021; openai/guided-diffusion), K = 20 DDIM (eta 0) on the
    1000-step linear schedule, same diffusers DDIMScheduler spacing as DiT. cond=True: the class-conditional model
    (256x256_diffusion.pt), unguided (no classifier, no CFG: it was not trained with a null class). cond=False: the
    unconditional model (256x256_diffusion_uncond.pt), the ImageNet prior of the DPS benchmark. The latent is the image
    itself in [-1, 1]; learn_sigma outputs 6 channels, the first 3 are eps."""

    def __init__(self, cond: bool, device="cuda", K=20, spacing="leading"):
        import torchvision.models as tv_models
        from diffusers import DDIMScheduler
        from guided_diffusion.script_util import create_model
        self.name = "adm" if cond else "admu"
        self.cond_model = cond
        self.device = torch.device(device)
        self.net = create_model(image_size=256, num_channels=256, num_res_blocks=2, learn_sigma=True,
                                class_cond=cond, attention_resolutions="32,16,8", num_head_channels=64,
                                resblock_updown=True, use_fp16=True, use_scale_shift_norm=True)
        ckpt = "256x256_diffusion.pt" if cond else "256x256_diffusion_uncond.pt"
        self.net.load_state_dict(torch.load(os.path.join(ADM_WEIGHTS, ckpt), map_location="cpu"))
        self.net.convert_to_fp16()
        # The released AttentionBlock always wraps itself in guided-diffusion's own gradient checkpoint, whose backward
        # differentiates w.r.t. the block parameters and fails when they are frozen (DPS's copy makes it conditional on
        # use_checkpoint). Call the block's forward directly: identical outputs; run_bench checkpoints steps itself.
        from guided_diffusion.unet import AttentionBlock
        for mod in self.net.modules():
            if isinstance(mod, AttentionBlock):
                mod.forward = mod._forward
        self.net.to(self.device).eval().requires_grad_(False)
        sch = DDIMScheduler(num_train_timesteps=1000, beta_schedule="linear", beta_start=1e-4, beta_end=0.02,
                            clip_sample=False, set_alpha_to_one=True)
        sch.set_timesteps(K, device=self.device)
        self.timesteps = [int(t) for t in sch.timesteps]
        self.alphas_cumprod = sch.alphas_cumprod.to(self.device, dtype=torch.float32)
        if spacing == "karras":
            self.timesteps = karras_timesteps(sch.alphas_cumprod, K)
        elif spacing != "leading":
            raise ValueError(f"unknown spacing {spacing!r}")
        self.spacing = spacing
        self.K, self.shape = K, (3, 256, 256)
        self.convnext = tv_models.convnext_base(weights=tv_models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
        self.convnext.to(self.device).eval().requires_grad_(False)

    def cond(self, class_id: int):
        return int(class_id)

    def _alphas(self, j):
        a_t = self.alphas_cumprod[self.timesteps[j]]
        a_prev = self.alphas_cumprod[self.timesteps[j + 1]] if j + 1 < self.K else torch.ones((), device=self.device)
        return a_t, a_prev

    def step(self, z, j, c):
        a_t, a_prev = self._alphas(j)
        t = torch.full((z.shape[0],), self.timesteps[j], device=self.device, dtype=torch.long)
        y = torch.full((z.shape[0],), c, device=self.device, dtype=torch.long) if self.cond_model else None
        eps = self.net(z, t, y=y)[:, :3].float()
        x0_hat = (z - torch.sqrt(1.0 - a_t) * eps) / torch.sqrt(a_t)
        return torch.sqrt(a_prev) * x0_hat + torch.sqrt(1.0 - a_prev) * eps, x0_hat

    def renoise(self, z_j, j, w, c):
        """As DiT.renoise: x0_hat at step j (no gradient) mixed with w at step j's level, differentiable in w."""
        a_t, _ = self._alphas(j)
        with torch.no_grad():
            x0_hat = self.step(z_j, j, c)[1]
        return torch.sqrt(a_t) * x0_hat + torch.sqrt(1.0 - a_t) * w

    def decode(self, z):
        return ((z.float() + 1.0) * 0.5).clamp(0.0, 1.0)


def karras_timesteps(alphas_cumprod, K, rho=7.0):
    """EDM / Karras et al. (2022) step spacing on a discrete DDPM schedule (exp32 A18 noise-schedule test): K noise
    levels sigma_j = (s_max^(1/rho) + j / (K - 1) (s_min^(1/rho) - s_max^(1/rho)))^rho between the schedule's own
    sigma(999) and sigma(0), sigma = sqrt((1 - abar) / abar), each mapped to the training timestep with the nearest
    log sigma (as k-diffusion's discrete-schedule wrappers do). Descending, distinct, 999 ... 0."""
    sig = ((1 - alphas_cumprod) / alphas_cumprod).sqrt().double()
    s_max, s_min = float(sig[-1]), float(sig[0])
    j = torch.arange(K, dtype=torch.float64)
    target = (s_max ** (1 / rho) + j / (K - 1) * (s_min ** (1 / rho) - s_max ** (1 / rho))) ** rho
    ts = [int((sig.log() - torch.log(t)).abs().argmin()) for t in target]
    assert all(a > b for a, b in zip(ts, ts[1:])), ts
    return ts


def load_model(name: str, device="cuda", K=20, res=None, cfg=None, shift=None, spacing=None):
    """res: generation resolution in pixels, SD3.5 only (exp32's dimensionality test, A11). None = each model's
    native resolution; the latent dimension is 16 * (res/8)^2. DiT and ADM have one trained resolution each.
    cfg: classifier-free guidance scale, SD3.5 only (exp32's conditioning-strength test, A13). None = the
    released default, 4.5. DiT's CFG is fixed at 2.0 and ADM runs unguided.
    shift: flow-matching timestep shift, SD3.5 only (exp32's noise-schedule test, A16). None = the released
    default, 3.0. A larger shift spends more of the chain at high noise. DiT and ADM are not flow models.
    spacing: DDIM step spacing, ADM only (A18, the noise-schedule test on a DDPM model). None = diffusers' 'leading'
    spacing every earlier ADM run used; 'karras' = EDM's rho = 7 spacing (karras_timesteps).
    DiT accepts cfg (A19, conditioning strength on a second model); None = its 2.0."""
    if name in ("adm", "admu"):
        assert res is None and cfg is None and shift is None, "ADM is 256 px only and runs unguided"
        return ADM(cond=name == "adm", device=device, K=K, spacing=spacing or "leading")
    assert spacing is None, "--spacing is ADM only"
    if name == "sd35":
        return SD35(device, K=K, res=512 if res is None else res, cfg=4.5 if cfg is None else cfg, shift=shift)
    assert res is None and shift is None, "DiT-XL/2 is 256 px only"
    return DiT(device, K=K, cfg=2.0 if cfg is None else cfg)
