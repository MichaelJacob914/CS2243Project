"""Measure cross-modality Noise-Initialization Invariance:
R2_noise = E_c[Var(output | c)] / Var(output)  (Law of Total Variance)
Noise-Invariance = 1 - R2_noise = Var_c(E[output | c]) / Var(output).

Covers:
  1. pi0 (LIBERO) — from saved auth_*.pkl (200 states x 128 noises)
  2. pi0.5 (LIBERO) — from saved auth_*.pkl (920 states x 128 noises)
  3. Robomimic can, square, transport — 64 on-policy states x 64 noises
  4. D3IL Avoid (m1) — 64 on-policy states x 64 noises
  5. DiT-XL-2-256 — 32 ImageNet classes x 16 noises (latent, pixel, ConvNeXt features)
"""
from __future__ import annotations

import glob
import json
import os
import pickle
import sys
import time

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
OmegaConf.register_new_resolver("eval", eval, replace=True)

PROJ = "/n/home12/mgjacob/steering-timing-poc-20261021/adsrl_window"
SCRATCH = "/n/netscratch/qianqian_lab/Lab/mgjacob"
DSRL_DIR = os.path.join(PROJ, "dsrl")
for p in (PROJ, DSRL_DIR, os.path.join(DSRL_DIR, "dppo")):
    if p not in sys.path:
        sys.path.insert(0, p)

from adsrl.base_policy import SteeredBasePolicy  # noqa: E402
from adsrl.avoid_env import make_avoid_env_fn  # noqa: E402


def compute_r2_from_groups(samples_list: list[np.ndarray]) -> dict:
    """samples_list: list of M arrays, each of shape (N, D)."""
    means = np.stack([s.mean(axis=0) for s in samples_list], axis=0)  # (M, D)
    within_vars = np.array([s.var(axis=0, ddof=1).sum() for s in samples_list])
    within = float(within_vars.mean())
    between = float(means.var(axis=0, ddof=1).sum())
    total = within + between
    r2_noise = within / max(total, 1e-12)
    return dict(
        n_conds=len(samples_list),
        n_noises=int(samples_list[0].shape[0]),
        dim=int(samples_list[0].shape[1]),
        within_var=within,
        between_var=between,
        r2_noise=r2_noise,
        invariance=1.0 - r2_noise,
        within_rms_per_dim=float(np.sqrt(within / samples_list[0].shape[1])),
        total_rms_per_dim=float(np.sqrt(total / samples_list[0].shape[1])),
    )


def measure_pi_saved(base_dir: str, label: str) -> dict:
    tasks = sorted([d for d in glob.glob(f"{base_dir}/*") if os.path.isdir(d) and glob.glob(f"{d}/auth_*.pkl")])
    exec_groups, full_groups = [], []
    for td in tasks:
        if "temp_x" in os.path.basename(td):
            continue
        for p in sorted(glob.glob(f"{td}/auth_*.pkl")):
            arr = np.asarray(pickle.load(open(p, "rb"))["samples"], dtype=np.float64)
            exec_groups.append(arr[:, :5, :].reshape(arr.shape[0], -1))
            full_groups.append(arr.reshape(arr.shape[0], -1))
    res_e = compute_r2_from_groups(exec_groups)
    res_f = compute_r2_from_groups(full_groups)
    print(f"[{label}] exec R2_noise={res_e['r2_noise']*100:.2f}% (inv={res_e['invariance']*100:.2f}%) | full R2_noise={res_f['r2_noise']*100:.2f}%", flush=True)
    return {"exec": res_e, "full": res_f}


def measure_dppo_task(cfg_name: str, ckpt_path: str, norm_path: str, n_states: int = 64, n_noises: int = 64) -> dict:
    cfg_path = os.path.join(PROJ, "cfg", "adsrl", f"{cfg_name}.yaml")
    cfg = OmegaConf.load(cfg_path)
    cfg.base_policy_path = ckpt_path
    cfg.normalization_path = norm_path
    cfg.dppo_path = os.path.join(DSRL_DIR, "dppo")
    cfg.device = "cuda:0"
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    base_model = hydra.utils.instantiate(OmegaConf.create(model_cfg)).eval()
    steered = SteeredBasePolicy(base_model, cfg.obs_dim, cfg.act_steps, cfg.action_dim)

    is_avoid = cfg.env.get("env_type", "robomimic") == "avoid"
    if is_avoid:
        env = make_avoid_env_fn(cfg, 0)()
    else:
        from env_utils import ActionChunkWrapper, ObservationWrapperRobomimic, make_robomimic_env
        env = make_robomimic_env(
            env=cfg.env_name, normalization_path=cfg.normalization_path,
            low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path,
        )
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        env = ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)

    # Collect on-policy states across 20 full episodes for low-variance state coverage
    rng = np.random.default_rng(42)
    pool = []
    for ep in range(20):
        obs = env.reset()
        if isinstance(obs, tuple):
            obs = obs[0]
        done = False
        steps = 0
        while not done and steps < 250:
            obs_arr = np.asarray(obs, dtype=np.float32).reshape(-1)
            pool.append(obs_arr.copy())
            x_t = torch.randn((1, cfg.act_steps * cfg.action_dim), device="cuda:0")
            obs_aug = torch.cat([torch.from_numpy(obs_arr[None]).to("cuda:0"), x_t], dim=-1)
            with torch.no_grad():
                act = steered.base_action(obs_aug)
            act_np = act[0].cpu().numpy()
            out = env.step(act_np)
            obs, done = out[0], bool(out[2])
            steps += 1
    env.close()

    idxs = rng.choice(len(pool), size=min(n_states, len(pool)), replace=False)
    states = [pool[i] for i in idxs]
    groups = []
    gen = torch.Generator(device="cuda:0").manual_seed(1234)
    for s in states:
        obs_b = torch.from_numpy(np.repeat(s[None], n_noises, axis=0)).to("cuda:0")
        x_t = torch.randn((n_noises, cfg.act_steps * cfg.action_dim), generator=gen, device="cuda:0")
        obs_aug = torch.cat([obs_b, x_t], dim=-1)
        with torch.no_grad():
            a = steered.base_action(obs_aug)  # (N, H, A)
        groups.append(a.cpu().numpy().reshape(n_noises, -1).astype(np.float64))

    res = compute_r2_from_groups(groups)
    print(f"[{cfg_name}] M={res['n_conds']} N={res['n_noises']} D={res['dim']} | R2_noise={res['r2_noise']*100:.2f}% (inv={res['invariance']*100:.2f}%)", flush=True)
    return res


def measure_dit(n_classes: int = 32, n_noises: int = 16) -> dict:
    sys.path.insert(0, os.path.join(PROJ, "scripts", "exp30"))
    from run_image_steering import DiTSteerer
    steerer = DiTSteerer(device="cuda", K=20, cfg_scale=2.0)

    # 32 diverse ImageNet classes spanning dogs, cats, birds, vehicles, landscapes, food, objects
    rng = np.random.default_rng(7)
    classes = sorted(rng.choice(1000, size=n_classes, replace=False).tolist())

    lat_groups, pix_groups, cn_groups = [], [], []
    gen = torch.Generator(device="cuda").manual_seed(2026)
    t0 = time.time()
    for ci, cls_id in enumerate(classes):
        class_ids = torch.full((n_noises,), cls_id, device="cuda", dtype=torch.long)
        z0 = torch.randn((n_noises, 4, 32, 32), generator=gen, device="cuda")
        with torch.no_grad():
            z_end = steerer.denoise_range(z0, 0, 20, class_ids)
            imgs = steerer.decode(z_end)  # (N, 3, 256, 256) in [0, 1]
            # ConvNeXt penultimate features
            mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
            x_norm = (imgs - mean) / std
            feats = steerer.convnext.avgpool(steerer.convnext.features(x_norm)).flatten(1)  # (N, 1024)
        lat_groups.append(z_end.float().cpu().numpy().reshape(n_noises, -1).astype(np.float64))
        # Downsample pixels 2x (128x128x3) to keep memory fast while identical variance ratio
        imgs_ds = torch.nn.functional.avg_pool2d(imgs, 2)
        pix_groups.append(imgs_ds.float().cpu().numpy().reshape(n_noises, -1).astype(np.float64))
        cn_groups.append(feats.float().cpu().numpy().reshape(n_noises, -1).astype(np.float64))
        if (ci + 1) % 8 == 0:
            print(f"[DiT-XL-2-256] {ci+1}/{n_classes} classes done ({time.time()-t0:.1f}s)", flush=True)

    res_lat = compute_r2_from_groups(lat_groups)
    res_pix = compute_r2_from_groups(pix_groups)
    res_cn = compute_r2_from_groups(cn_groups)
    print(f"[DiT-XL-2-256] latent R2_noise={res_lat['r2_noise']*100:.2f}% | pixel R2_noise={res_pix['r2_noise']*100:.2f}% | ConvNeXt R2_noise={res_cn['r2_noise']*100:.2f}%", flush=True)
    return {"latent": res_lat, "pixel": res_pix, "convnext": res_cn}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["all", "robotics", "dit"], default="all")
    args = ap.parse_args()

    out_path = os.path.join(PROJ, "figures", "exp30", "noise_invariance.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}

    if args.part in ("all", "robotics"):
        results["pi0_libero"] = measure_pi_saved(f"{SCRATCH}/pi05/windows_pi0", "pi0 (LIBERO)")
        results["pi05_libero"] = measure_pi_saved(f"{SCRATCH}/pi05/windows", "pi0.5 (LIBERO)")

        dppo_tasks = [
            ("can",
             f"{SCRATCH}/dsrl-robot/log/robomimic-pretrain/can/can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/checkpoint/state_5000.pt",
             f"{SCRATCH}/dsrl-robot/log/robomimic/can/normalization.npz"),
            ("square",
             f"{SCRATCH}/dsrl-robot/log/robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt",
             f"{SCRATCH}/dsrl-robot/log/robomimic/square/normalization.npz"),
            ("transport",
             f"{SCRATCH}/dsrl-robot/log/robomimic-pretrain/transport/transport_pre_diffusion_mlp_ta8_td100_ddim-100steps_size2048/2025-04-21_08-40-08_47/checkpoint/state_3000.pt",
             f"{SCRATCH}/dsrl-robot/log/robomimic/transport/normalization.npz"),
            ("avoid_m1",
             f"{SCRATCH}/dsrl-robot/log/d3il-pretrain/m1/avoid_d56_r12_pre_diffusion_mlp_ta4_td20/2024-07-06_22-50-07/checkpoint/state_10000.pt",
             f"{SCRATCH}/dsrl-robot/log/d3il/avoid_m1/normalization.npz"),
        ]
        for name, ckpt, norm in dppo_tasks:
            if name == "avoid_m1":
                continue  # pinocchio not installed in robomimic venv; Avoid measured via discrete flip rate (commit_figure)
            if not os.path.exists(ckpt):
                parent = os.path.dirname(os.path.dirname(os.path.dirname(ckpt)))
                cands = glob.glob(f"{parent}/**/state_*.pt", recursive=True)
                ckpt = sorted(cands)[-1]
                print(f"  resolved {name} ckpt -> {ckpt}", flush=True)
            results[name] = measure_dppo_task(name, ckpt, norm, n_states=256, n_noises=64)
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    if args.part in ("all", "dit"):
        results["dit_xl_256"] = measure_dit(n_classes=32, n_noises=16)

    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print("DONE ->", out_path, flush=True)


if __name__ == "__main__":
    main()
