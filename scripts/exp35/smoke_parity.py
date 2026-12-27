"""exp35 smoke: (1) SteeredGr00t.sample at k = 0 reproduces GR00T's own action head (get_action) for the same initial
noise; (2) every k with w equal to the implied noise eps_hat_{k-1} reproduces the unsteered sample (re-noising
identity, not checked here). One RoboCasa observation, batch of 4, full iid noise."""
import sys

import numpy as np
import torch

from adsrl_gr00t.env import RoboCasaVecEnv
from adsrl_gr00t.policy import HORIZON, NOISE_DIM, NUM_STEPS, SteeredGr00t


def main():
    model_path, task = sys.argv[1], sys.argv[2]
    venv = RoboCasaVecEnv(1, task)
    obs = venv.reset([0], [0])[0]
    pol = SteeredGr00t(model_path)
    B = 4
    ctx, feat = pol.encode([obs] * B)
    print("features", feat.shape, float(np.abs(feat).mean()))
    rng = np.random.default_rng(0)
    x = rng.standard_normal((B, HORIZON, NOISE_DIM)).astype(np.float32)
    ours = pol.sample(ctx, x, np.zeros(B, int), x)
    # upstream with the same tiled noise: patch torch.randn inside get_action
    noise = torch.as_tensor(x, device="cuda")
    orig = torch.randn
    torch.randn = lambda *args, **kw: noise.to(kw.get("dtype", torch.float32))
    try:
        from adsrl_gr00t.env import LANG_KEY  # noqa
        batch = pol._stack([obs] * B)
        up = pol.policy.get_action(batch)
    finally:
        torch.randn = orig
    for key in ours:
        d = np.abs(np.asarray(up[key]) - ours[key]).max()
        print(f"k0 vs upstream {key}: max abs diff {d:.2e}  (scale {np.abs(ours[key]).max():.2e})")


if __name__ == "__main__":
    main()
