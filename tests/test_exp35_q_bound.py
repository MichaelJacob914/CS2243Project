"""exp35: the optional TD-target clip (SACAgent q_bounds) and the off-by-default flag.

Run on a compute node: python tests/test_exp35_q_bound.py
"""

import numpy as np
import torch

from adsrl_gr00t.agent import SACAgent


def batch(n, obs_dim, act_dim, rng):
    return dict(obs=rng.standard_normal((n, obs_dim)).astype(np.float32),
                act=rng.uniform(-1, 1, (n, act_dim)).astype(np.float32),
                rew=-np.ones(n, np.float32), mask=np.ones(n, np.float32),
                next_obs=rng.standard_normal((n, obs_dim)).astype(np.float32))


def main():
    rng = np.random.default_rng(0)
    obs_dim, act_dim = 8, 4
    b = batch(64, obs_dim, act_dim, rng)

    # Off by default: identical updates with and without the argument.
    a0 = SACAgent(obs_dim, act_dim, seed=0, device="cpu")
    a1 = SACAgent(obs_dim, act_dim, seed=0, device="cpu", q_bounds=None)
    i0, i1 = a0.update(b), a1.update(b)
    assert i0 == i1, (i0, i1)

    # On: a target critic pushed far above 0 gives targets clipped to hi = 0, so Q is fit toward <= 0.
    lo, hi = -1.0 / (1.0 - 0.999), 0.0
    a2 = SACAgent(obs_dim, act_dim, seed=0, device="cpu", q_bounds=(lo, hi))
    with torch.no_grad():
        for q in a2.target_critic.qs:
            q[-1].bias.fill_(1e4)
    for _ in range(200):
        a2.update(b)
    q = a2.critic(torch.as_tensor(b["obs"]), torch.as_tensor(b["act"])).mean().item()
    assert q < 1.0, q
    print("q_bound tests OK, clipped Q mean", round(q, 3))


if __name__ == "__main__":
    main()
