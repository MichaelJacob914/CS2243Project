"""exp35: HybridSACAgent (adaptive k) on GR00T features.

Checks the action layout, deterministic k = argmax pi(k), the TD-target clip, that pi(k) moves toward the step whose
actions the critic prefers, and checkpoint round trip. Run on a compute node: python tests/test_exp35_hybrid.py
"""

import numpy as np
import torch

from adsrl_gr00t.agent import HybridSACAgent

OBS, D, K = 8, 6, 4


def batch(n, rng, k_rewarded=None):
    """Random transitions; with k_rewarded, chunks taken at that k end the episode with reward 0 (success)."""
    k = rng.integers(0, K, n)
    act = np.concatenate([np.eye(K, dtype=np.float32)[k], rng.uniform(-1, 1, (n, D)).astype(np.float32)], 1)
    done = (k == k_rewarded) if k_rewarded is not None else np.zeros(n, bool)
    return dict(obs=rng.standard_normal((n, OBS)).astype(np.float32), act=act,
                rew=np.where(done, 0.0, -1.0).astype(np.float32), mask=np.where(done, 0.0, 1.0).astype(np.float32),
                next_obs=rng.standard_normal((n, OBS)).astype(np.float32))


def main():
    rng = np.random.default_rng(0)
    ag = HybridSACAgent(OBS, D, K, seed=0, hidden=(64, 64), num_qs=4, device="cpu", discount=0.9,
                        q_bounds=(-10.0, 0.0))
    obs = rng.standard_normal((5, OBS)).astype(np.float32)
    k, w = ag.act(obs)
    assert k.shape == (5,) and w.shape == (5, D) and k.min() >= 0 and k.max() < K and np.abs(w).max() <= 1.0
    kd, _ = ag.act(obs, deterministic=True)
    log_pk, _, _ = ag.actor(torch.as_tensor(obs))
    assert (kd == log_pk.argmax(-1).numpy()).all()

    # pi(k) learns to prefer the step whose chunks succeed
    for _ in range(1500):
        info = ag.update(batch(128, rng, k_rewarded=2))
    pk = [info[f"pk{j}"] for j in range(K)]
    assert int(np.argmax(pk)) == 2, pk
    assert info["q"] <= 1.0, info  # clipped targets keep Q <= hi

    # checkpoint round trip
    ag2 = HybridSACAgent(OBS, D, K, seed=1, hidden=(64, 64), num_qs=4, device="cpu")
    ag2.load_state_dict(ag.state_dict())
    a1, a2 = ag.act(obs, deterministic=True), ag2.act(obs, deterministic=True)
    assert (a1[0] == a2[0]).all() and np.allclose(a1[1], a2[1])
    print("hybrid tests OK, pi(k) =", np.round(pk, 3), "k_entropy", round(info["k_entropy"], 3))


if __name__ == "__main__":
    main()
