"""Diffusion Policy (Chi et al. 2023) low-dim checkpoints as DPPO-style models for the window estimators.

The released policies are epsilon-prediction DDPM-100 models with the squaredcos_cap_v2 schedule and x0 clipping to
[-1, 1]. DPPO's DiffusionModel uses the same cosine schedule and clamp, so we wrap Chi's network (ConditionalUnet1D or
TransformerForDiffusion, original code, EMA weights) in a DPPO DiffusionModel with use_ddim=True and K DDIM steps.
Unstated choice: we sample with deterministic DDIM-K (as steering needs) instead of the released DDPM-100 sampler.
Observation conditioning: n_obs_steps normalized observations from the task's own dataset class (original code),
normalized with the checkpoint's normalizer. Actions stay in the policy's normalized space. Only checkpoints that
condition on observations (unet obs_as_global_cond, transformer obs_as_cond) and predict the full horizon are used.
"""
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from paths import DP_DATA as DATA  # noqa: F401  (also puts DPPO and the Diffusion Policy code on sys.path)
from paths import DP_ZOO as ZOO


class DPNet(torch.nn.Module):
    """network(x (B, H, A), t (B,), cond={"state": (B, To*Do)}) -> epsilon, as DPPO networks are called."""

    def __init__(self, net, kind, To, Do):
        super().__init__()
        self.net, self.kind, self.To, self.Do = net, kind, To, Do

    def forward(self, x, t, cond=None, **kw):
        s = cond["state"].reshape(len(x), -1)
        if self.kind == "unet":
            return self.net(x, t, global_cond=s)
        return self.net(x, t, cond=s.view(len(x), self.To, self.Do))


def _resolvers():
    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)


def load(name, K, device):
    """name = '<task>_<cnn|transformer>'. Returns (DPPO DiffusionModel wrapper, info dict)."""
    import hydra
    from model.diffusion.diffusion import DiffusionModel  # DPPO

    _resolvers()
    p = torch.load(f"{ZOO}/{name}.pt", map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(p["cfg"])
    pol = cfg.policy
    kind = "unet" if "unet" in pol._target_ else "transformer"
    as_cond = bool(pol.get("obs_as_global_cond", False)) if kind == "unet" else bool(pol.get("obs_as_cond", False))
    if not as_cond or bool(pol.get("pred_action_steps_only", False)):
        raise ValueError(f"{name}: needs observation conditioning and full-horizon prediction")
    net = hydra.utils.instantiate(pol.model)
    sd = p["state_dict"]
    net.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")})
    norm = {".".join(k.split(".")[2:]): v for k, v in sd.items()
            if k.startswith("normalizer.params_dict.") and len(k.split(".")) == 4}
    To, Do, A, H = int(pol.n_obs_steps), int(pol.obs_dim), int(pol.action_dim), int(pol.horizon)
    m = DiffusionModel(network=DPNet(net, kind, To, Do), horizon_steps=H, obs_dim=To * Do, action_dim=A,
                       device=device, denoised_clip_value=1.0, randn_clip_value=3, denoising_steps=100,
                       predict_epsilon=True, use_ddim=True, ddim_steps=K).to(device).eval()
    return m, {"cfg": cfg, "norm": norm, "To": To, "Do": Do, "kind": kind}


def states(info, n, rng):
    """n random (To, Do) observation windows from the task's training dataset, normalized and flattened."""
    _resolvers()
    import hydra
    dcfg = OmegaConf.to_container(info["cfg"].task.dataset, resolve=True)
    for key in ("zarr_path", "dataset_path", "dataset_dir"):
        if key in dcfg:
            dcfg[key] = os.path.join(DATA, dcfg[key].split("data/", 1)[1])
    dcfg["horizon"] = max(int(info["To"]), 2)
    for key in ("pad_before", "pad_after"):
        if key in dcfg:
            dcfg[key] = 0
    ds = hydra.utils.instantiate(OmegaConf.create(dcfg))
    idx = rng.choice(len(ds), size=min(n, len(ds)), replace=False)
    obs = np.stack([np.asarray(ds[int(i)]["obs"])[: info["To"]] for i in idx]).astype(np.float32)
    sc, of = info["norm"]["obs.scale"].numpy(), info["norm"]["obs.offset"].numpy()
    return (obs * sc + of).reshape(len(obs), -1).astype(np.float32)
