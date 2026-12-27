"""exp35 diagnostic: how the agent's z (the 3 x 12 low-frequency noise coefficients) evolves over a run's replay buffer.

Splits the buffer (in insertion order) into eighths and prints, per eighth: mean |z|, std, the share of coordinates
within 8 % of the tanh bound b (saturated), the mean absolute per-coordinate mean, and the number of successful
terminal transitions (reward 0). Usage: python buffer_z_stats.py <logdir>/checkpoint.pt [...]
"""

import sys

import numpy as np
import torch

for path in sys.argv[1:]:
    s = torch.load(path, weights_only=False, map_location="cpu")
    bound = s["args"]["action_magnitude"]
    act, rew = np.asarray(s["buffer"]["act"]), np.asarray(s["buffer"]["rew"])
    print(f"{path.split('/')[-2]} n {len(act)} env_steps {s['st']['env_steps']} bound {bound:g}")
    edges = np.linspace(0, len(act), 9).astype(int)
    for lo, hi in zip(edges[:-1], edges[1:]):
        z = act[lo:hi]
        print(f"  [{lo:6d},{hi:6d}) |z| mean {np.abs(z).mean():.2f} std {z.std():.2f} "
              f"saturated {np.mean(np.abs(z) > 0.92 * bound):.2f} per-dim mean-abs {np.abs(z.mean(0)).mean():.2f} "
              f"succ-terminals {(rew[lo:hi] == 0).sum()}")
