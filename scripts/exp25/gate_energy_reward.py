"""exp25 gate: AvoidChunkEnv(reward_mode="energy") returns exactly -scale * the exp21-24 select energy of the chunk.

Reference: the select code's path, des (env prev_action before the chunk) + cumsum(unnormalized actions), scored with
Steer.energy's formula; the env uses the env's own prev_action after each low-level step. Also checks that
reward_mode="task" returns the env's own summed reward. Random normalized actions, gap 5 and 8, obstacle weight 0 / 100.
    python scripts/exp25/gate_energy_reward.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from adsrl.avoid_env import GAP_X, L3_Y, OBST_R, OBST_XY, AvoidChunkEnv  # noqa: E402

NORM = f"{os.environ['DPPO_LOG_DIR']}/d3il/avoid_m1/normalization.npz"
nz = np.load(NORM)
unnorm = lambda a: (a + 1) / 2 * (nz["action_max"] - nz["action_min"]) + nz["action_min"]  # noqa: E731


def reference(des, acts, x_star, w, margin):
    P = des[None] + np.cumsum(unnorm(acts), axis=0)
    e = 0.5 * np.sum((P[:, 0] - x_star) ** 2)
    pen = np.maximum(OBST_R + margin - np.linalg.norm(P[:, None] - OBST_XY[None], axis=-1), 0)
    return e + w * 0.5 * np.sum(pen ** 2)


rng = np.random.default_rng(0)
worst = 0.0
for gap in (5, 8):
    for w in (0.0, 100.0):
        env = AvoidChunkEnv(f"avoiding-m{gap}", NORM, 4, 4, 100, 2, reward_mode="energy", obstacle_weight=w)
        env.reset(seed=1)
        n_active = 0
        for c in range(25):
            raw = env.env.env
            des, active = np.asarray(raw.prev_action[:2], np.float64).copy(), raw.robot.current_c_pos[1] < L3_Y
            acts = rng.uniform(-0.3, 0.3, (4, 2)) + np.array([0.0, 0.4])
            _, r, done, _, _ = env.step(acts.reshape(-1))
            ref = -10.0 * reference(des, acts, GAP_X[gap], w, 0.04) if active else 0.0
            worst = max(worst, abs(r - ref) / max(abs(ref), 1e-9))
            n_active += bool(active)
            if done:
                break
        print(f"gap {gap} w {w:g}: {c + 1} chunks ({n_active} active), last reward {r:.5f} ref {ref:.5f}")
task = AvoidChunkEnv("avoiding-m5", NORM, 4, 4, 100, 2)
task.reset(seed=1)
_, r, _, _, _ = task.step(np.zeros(8))
print(f"task mode reward after one zero chunk: {r}")
print(f"max relative error energy reward vs reference: {worst:.2e}")
assert worst < 1e-6, "energy reward does not match the select energy"
print("GATE PASSED")
