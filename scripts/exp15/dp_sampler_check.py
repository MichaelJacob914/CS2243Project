"""Sanity check of dp_adapter: sample spread across noises for the same observation, DP's original policy
(predict_action, its DDPM-100 scheduler) vs our DDIM-K wrapper. Prints mean per-dim std of normalized actions.

    python scripts/exp15/dp_sampler_check.py can_ph_cnn can_ph_transformer
"""
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

import paths  # noqa: F401  (sys.path: repo, exp14, DPPO, Diffusion Policy)
import dp_adapter as D  # noqa: E402
import windows as W  # noqa: E402  exp14


def main(names):
    import hydra
    dev = "cuda"
    for name in names:
        m, info = D.load(name, 20, dev)
        s = torch.as_tensor(D.states(info, 4, np.random.default_rng(0)), device=dev)
        p = torch.load(f"{D.ZOO}/{name}.pt", map_location="cpu", weights_only=False)
        cfg = OmegaConf.create(p["cfg"])
        pol = hydra.utils.instantiate(cfg.policy)
        pol.load_state_dict(p["state_dict"])
        pol.to(dev).eval()
        n = 64
        for i in range(len(s)):
            si = s[i:i + 1].repeat(n, 1)
            ours = W.ddim_sample(m, {"state": si}, torch.randn((n, m.horizon_steps, m.action_dim), device=dev))
            raw = (si.view(n, info["To"], info["Do"]) - info["norm"]["obs.offset"].to(dev)) / info["norm"]["obs.scale"].to(dev)
            with torch.no_grad():
                orig = pol.predict_action({"obs": raw})["action_pred"]
            orig_n = orig * info["norm"]["action.scale"].to(dev) + info["norm"]["action.offset"].to(dev)
            print(f"{name} state {i}: std ours(DDIM20) {ours.std(0).mean():.4f}  orig(DDPM) {orig_n.std(0).mean():.4f}  "
                  f"mean |ours-orig| {(ours.mean(0) - orig_n.mean(0)).abs().mean():.4f}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
