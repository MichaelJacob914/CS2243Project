"""Which frozen policies the window study measures, and how each is loaded.

Task names:
- robomimic (DSRL/adsrl configs): lift, can, square, transport;
- DPPO finetune configs: avoid_m1..3, kitchen_*, one_leg, lamp, round_table, hopper, walker, halfcheetah;
- the DPPO "zoo": every non-image DPPO pretrained diffusion checkpoint, named <run dir>@<state> (zoo_urls.txt);
- Diffusion Policy (Chi et al. 2023) checkpoints: dp:<task>_<cnn|transformer> (dp_adapter.py).
GRIP[task] lists the gripper action dims (features grip<j>); guesses for kitchen (7 = first finger joint) and
furniture (9 = gripper command); none for Avoid (2-d xy) and gym locomotion.
"""

from __future__ import annotations

import os
import re

import numpy as np
import torch
from omegaconf import OmegaConf

from paths import DPPO_LOG, HERE, REPO

CKPT = {
    "lift": "robomimic-pretrain/lift/lift_pre_diffusion_mlp_ta4_td20/2024-06-28_14-47-58/checkpoint/state_5000.pt",
    "can": "robomimic-pretrain/can/can_pre_diffusion_mlp_ta4_td20/2024-06-28_13-29-54/checkpoint/state_5000.pt",
    "square": "robomimic-pretrain/square/square_pre_diffusion_mlp_ta4_td100_ddim-100steps/2025-04-11_19-13-26_44/checkpoint/state_3000.pt",
    "transport": "robomimic-pretrain/transport/transport_pre_diffusion_mlp_ta8_td100_ddim-100steps_size2048/2025-04-21_08-40-08_47/checkpoint/state_3000.pt",
}
GRIP = {"lift": [6], "can": [6], "square": [6], "transport": [6, 13]}
DATA = {t: f"robomimic/{t}" for t in CKPT}
DPPO_CFG = {}  # tasks built from DPPO's finetune config (model.actor block) instead of a DSRL config
for name, cfgp, ck, data, grip in [
    ("avoid_m1", "d3il/finetune/avoid_m1", "d3il-pretrain/m1/avoid_d56_r12_pre_diffusion_mlp_ta4_td20/2024-07-06_22-50-07/checkpoint/state_10000.pt", "d3il/avoid_m1", []),
    ("avoid_m2", "d3il/finetune/avoid_m2", "d3il-pretrain/m2/avoid_d57_r12_pre_diffusion_mlp_ta4_td20/2024-07-07_13-12-09/checkpoint/state_15000.pt", "d3il/avoid_m2", []),
    ("avoid_m3", "d3il/finetune/avoid_m3", "d3il-pretrain/m3/avoid_d58_r12_pre_diffusion_mlp_ta4_td20/2024-07-07_13-54-54/checkpoint/state_15000.pt", "d3il/avoid_m3", []),
    ("kitchen_complete", "gym/finetune/kitchen-complete-v0", "gym-pretrain/kitchen-complete-v0_pre_diffusion_mlp_ta4_td20/2024-10-20_16-47-42_42/checkpoint/state_8000.pt", "gym/kitchen-complete-v0", [7]),
    ("kitchen_partial", "gym/finetune/kitchen-partial-v0", "gym-pretrain/kitchen-partial-v0_pre_diffusion_mlp_ta4_td20/2024-10-20_16-48-29_42/checkpoint/state_8000.pt", "gym/kitchen-partial-v0", [7]),
    ("kitchen_mixed", "gym/finetune/kitchen-mixed-v0", "gym-pretrain/kitchen-mixed-v0_pre_diffusion_mlp_ta4_td20/2024-10-20_16-48-28_42/checkpoint/state_8000.pt", "gym/kitchen-mixed-v0", [7]),
    ("one_leg", "furniture/finetune/one_leg_low", "furniture-pretrain/one_leg/one_leg_low_dim_pre_diffusion_mlp_ta8_td100/2024-07-22_20-01-16/checkpoint/state_8000.pt", "furniture/one_leg_low", [9]),
    ("lamp", "furniture/finetune/lamp_low", "furniture-pretrain/lamp/lamp_low_dim_pre_diffusion_mlp_ta8_td100/2024-07-23_01-28-20/checkpoint/state_8000.pt", "furniture/lamp_low", [9]),
    ("round_table", "furniture/finetune/round_table_low", "furniture-pretrain/round_table/round_table_low_dim_pre_diffusion_mlp_ta8_td100/2024-07-23_01-28-26/checkpoint/state_8000.pt", "furniture/round_table_low", [9]),
    ("hopper", "gym/finetune/hopper-v2", "gym-pretrain/hopper-medium-v2_pre_diffusion_mlp_ta4_td20/2024-06-12_23-10-05/checkpoint/state_3000.pt", "gym/hopper-medium-v2", []),
    ("walker", "gym/finetune/walker2d-v2", "gym-pretrain/walker2d-medium-v2_pre_diffusion_mlp_ta4_td20/2024-06-12_23-06-12/checkpoint/state_3000.pt", "gym/walker2d-medium-v2", []),
    ("halfcheetah", "gym/finetune/halfcheetah-v2", "gym-pretrain/halfcheetah-medium-v2_pre_diffusion_mlp_ta4_td20/2024-06-12_23-04-42/checkpoint/state_3000.pt", "gym/halfcheetah-medium-v2", []),
]:
    DPPO_CFG[name], CKPT[name], DATA[name], GRIP[name] = cfgp, ck, data, grip
# Zoo: every non-image DPPO pretrained diffusion checkpoint (zoo_urls.txt, from dppo/script/download_url.py), named
# <run dir>@<state>. Network from DPPO's pretrain config; horizon (ta) and denoising steps (td) from the run name.
ZOO = {}
_RE = re.compile(r"^(?P<env>.+?)_pre_diffusion_(?P<arch>mlp|unet)_ta(?P<ta>\d+)_td(?P<td>\d+)$")
for line in open(os.path.join(HERE, "zoo_urls.txt")):
    rel = line.split()[0]
    run, date, _, st = rel.split("/")
    m = _RE.match(run)
    env, arch, ta, td = m["env"], m["arch"], int(m["ta"]), int(m["td"])
    if date.endswith("_0"):  # robomimic -ph dataset variants: data not downloaded
        continue
    if env.startswith("avoid"):
        mk = {"avoid_d56_r12": "m1", "avoid_d57_r12": "m2", "avoid_d58_r12": "m3"}[env]
        yml, data, grip = f"d3il/pretrain/avoid_{mk}/pre_diffusion_mlp.yaml", f"d3il/avoid_{mk}", []
    elif env in ("lift", "can", "square", "transport"):
        yml = f"robomimic/pretrain/{env}/pre_diffusion_{arch}{'_ta1' if ta == 1 else ''}.yaml"
        data, grip = f"robomimic/{env}", GRIP[env]
    elif env.endswith("_dim"):  # furniture <task>_<low|med>_dim
        tk = env[: -len("_dim")]
        yml, data, grip = f"furniture/pretrain/{tk}/pre_diffusion_{arch}.yaml", f"furniture/{tk}", [9]
    else:  # gym locomotion and kitchen
        yml, data, grip = f"gym/pretrain/{env}/pre_diffusion_mlp.yaml", f"gym/{env}", [7] if "kitchen" in env else []
    name = f"{run}@{st.split('_')[1].split('.')[0]}"
    ZOO[name] = {"yaml": yml, "ta": ta, "td": td}
    CKPT[name], DATA[name], GRIP[name] = f"zoo/{rel}", data, grip


def task_cfg(task):
    """Hydra config whose `model` block builds the task's policy. Zoo and DPPO-config tasks are wrapped in DPPO's
    DiffusionEval with the robomimic DSRL template (x0 clip 1, noise clip 3); robomimic tasks use their adsrl config."""
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    if task in ZOO:
        z = ZOO[task]
        c = OmegaConf.load(os.path.join(REPO, "dsrl", "dppo", "cfg", z["yaml"]))
        c.horizon_steps, c.denoising_steps = z["ta"], z["td"]
        net = OmegaConf.to_container(c.model.network, resolve=True)
        if "mlp_dims" in net:  # some released checkpoints are narrower than the current config: read width from it
            sd = torch.load(f"{DPPO_LOG}/{CKPT[task]}", map_location="cpu", weights_only=True)["ema"]
            w0 = [v for k, v in sd.items() if k.endswith("mlp_mean.layers.0.weight")]
            if w0:
                net["mlp_dims"] = [int(w0[0].shape[0])] * len(net["mlp_dims"])
        return OmegaConf.create({"model": {
            "_target_": "model.diffusion.diffusion_eval.DiffusionEval", "ft_denoising_steps": 0,
            "predict_epsilon": True, "denoised_clip_value": 1.0, "randn_clip_value": 3,
            "network_path": CKPT[task], "network": net, "horizon_steps": z["ta"], "obs_dim": int(c.obs_dim),
            "action_dim": int(c.action_dim), "denoising_steps": z["td"], "device": "cpu", "use_ddim": True,
            "ddim_steps": 8, "controllable_noise": True}})
    if task in DPPO_CFG:  # DiffusionEval (as in the DSRL configs) around the task's pretrained actor network
        c = OmegaConf.load(os.path.join(REPO, "dsrl", "dppo", "cfg", DPPO_CFG[task], "ft_ppo_diffusion_mlp.yaml"))
        net = OmegaConf.to_container(c.model.actor, resolve=True)
        return OmegaConf.create({"model": {
            "_target_": "model.diffusion.diffusion_eval.DiffusionEval", "ft_denoising_steps": 0,
            "predict_epsilon": True, "denoised_clip_value": 1.0, "randn_clip_value": 3,
            "network_path": CKPT[task], "network": net, "horizon_steps": int(c.horizon_steps),
            "obs_dim": int(c.obs_dim), "action_dim": int(c.action_dim), "denoising_steps": int(c.denoising_steps),
            "device": "cpu", "use_ddim": True, "ddim_steps": 8, "controllable_noise": True}})
    p = os.path.join(REPO, "cfg", "adsrl", f"{task}.yaml")
    if not os.path.exists(p):  # lift: no adsrl config; DSRL's own
        p = os.path.join(REPO, "dsrl", "cfg", "robomimic", f"dsrl_{task}.yaml")
    return OmegaConf.load(p)


def dataset_states(task, n, rng):
    """n random dataset states of the task, normalized as the env does (as scripts/authority.py)."""
    states = np.load(f"{DPPO_LOG}/{DATA[task]}/train.npz")["states"].astype(np.float32)
    states = states.reshape(len(states), -1)
    print(f"{task}: {len(states)} dataset states, |max| {np.abs(states).max():.2f}", flush=True)
    if np.abs(states).max() > 1.5 and os.path.exists(f"{DPPO_LOG}/{DATA[task]}/normalization.pth"):  # furniture env wrapper
        from env.gym_utils.furniture_normalizer import LinearNormalizer
        nz = LinearNormalizer()
        nz.load_state_dict(torch.load(f"{DPPO_LOG}/{DATA[task]}/normalization.pth", map_location="cpu", weights_only=True))
        states = nz(torch.as_tensor(states), "observations", forward=True).numpy().astype(np.float32)
        print(f"{task}: normalized with the furniture LinearNormalizer, |max| {np.abs(states).max():.2f}", flush=True)
    elif np.abs(states).max() > 1.5:
        norm = np.load(f"{DPPO_LOG}/{DATA[task]}/normalization.npz")
        states = 2 * ((states - norm["obs_min"]) / (norm["obs_max"] - norm["obs_min"] + 1e-6) - 0.5)
    return states[rng.choice(len(states), size=min(n, len(states)), replace=False)]


def dp_grip(name):
    """Gripper dims of a Diffusion Policy checkpoint name (<task>_<arch>)."""
    t = name.rsplit("_", 1)[0]
    if t.startswith("transport"):
        return [6, 13]
    if t.split("_")[0] in ("lift", "can", "square", "tool"):
        return [6]
    return [7] if t == "kitchen" else []


def load_policy(task, ddim_steps, device):
    """(model, info): the frozen policy as a DPPO diffusion model with deterministic DDIM-ddim_steps; info is the
    Diffusion Policy checkpoint info (dp_adapter.load) for dp: tasks, else None. Registers GRIP/CKPT for dp: tasks."""
    if task.startswith("dp:"):
        import dp_adapter

        name = task[3:]
        GRIP[task], CKPT[task] = dp_grip(name), f"dp_zoo/{name}.pt"
        return dp_adapter.load(name, ddim_steps, device)
    from adsrl.model_utils import build_model

    model = build_model(task_cfg(task), device=device, ddim_steps=ddim_steps, network_path=f"{DPPO_LOG}/{CKPT[task]}")
    return model, None
