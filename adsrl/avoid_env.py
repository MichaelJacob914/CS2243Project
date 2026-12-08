"""D3IL Avoid (DPPO's avoid_m1/m2/m3 tasks) as a chunked gymnasium env for train_adsrl.py (env.env_type=avoid).

Original code: D3IL's gym_avoiding env (allenzren's fork, as DPPO uses it) + DPPO's D3ilLowdimWrapper (obs normalized
to [-1, 1] and actions unnormalized with the task's normalization.npz). Each step executes one action chunk of
act_steps low-level actions.

- Reward: DPPO's per-step Avoid reward, summed over the chunk (unchanged task definition: +1 after passing the task's
  required mode, +1 past the finish line, -0.1 permanently after a collision or leaving the corridor).
- Episode: DPPO's 100 low-level steps (max_episode_steps), no early termination (as in DPPO: the wrapper returns
  done=False).
- Success: DPPO's best_reward_threshold_for_success: an episode succeeds if any single low-level reward reaches it (2 =
  required mode passed and finish line reached). info["chunk_success"] flags chunks containing such a step.
Unstated choice: D3IL initializes MuJoCo slowly and DPPO staggers worker start (delay_init); we sleep rank * 0.5 s.

exp25 option env.reward_mode (default "task" = the reward above, unchanged): "energy" returns instead the exp21-24
branch-and-select energy of the chunk, negated and scaled: -scale * [0.5 sum_t (X_t[x] - x*)^2 + w * 0.5 sum_t,o
relu(r_o + margin - |X_t - c_o|)^2], X_t the desired end-effector positions after each low-level action of the chunk
(the env's prev_action), x* the level-3 gap centre of the env's mode (avoiding-m<g>), while the robot is below the
level-3 line at chunk start, 0 after (as the select energy). Success (info chunk_success) stays the task's.
"""
import re
import time

import gymnasium
import numpy as np
from gymnasium import spaces

# Copied from scripts/exp21/avoid_guidance.py (D3IL avoiding_objects.py): level-3 line, gap centres, obstacles.
L3_Y = 0.26
GAP_X = {5: 0.2625, 6: 0.425, 7: 0.575, 8: 0.7375}
OBST_XY = np.array([[0.5, -0.1], [0.425, 0.08], [0.575, 0.08], [0.35, 0.26], [0.5, 0.26], [0.65, 0.26]])
OBST_R = np.array([0.03, 0.025, 0.025, 0.025, 0.025, 0.025])


class AvoidChunkEnv(gymnasium.Env):
    def __init__(self, env_id, normalization_path, act_steps, obs_dim, max_episode_steps, success_threshold, rank=0,
                 reward_mode="task", energy_scale=10.0, obstacle_weight=0.0, obstacle_margin=0.04):
        assert reward_mode in ("task", "energy"), reward_mode
        self.reward_mode, self.energy_scale = reward_mode, float(energy_scale)
        self.obstacle_weight, self.obstacle_margin = float(obstacle_weight), float(obstacle_margin)
        self.x_star = GAP_X[int(re.fullmatch(r"avoiding-m(\d)", env_id)[1])] if reward_mode == "energy" else None
        time.sleep(0.5 * rank)
        import gym
        import gym_avoiding  # noqa: F401  registers avoiding-m5 ...
        from env.gym_utils.wrapper.d3il_lowdim import D3ilLowdimWrapper  # DPPO

        self.env = D3ilLowdimWrapper(gym.make(env_id, render=False).unwrapped, normalization_path=normalization_path)
        self.act_steps, self.max_episode_steps, self.thr = int(act_steps), int(max_episode_steps), float(success_threshold)
        a = self.env.action_space
        self.action_space = spaces.Box(low=-np.ones(a.shape[0] * self.act_steps, np.float32),
                                       high=np.ones(a.shape[0] * self.act_steps, np.float32), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.ones(obs_dim, np.float32), high=np.ones(obs_dim, np.float32), dtype=np.float32)
        self.count = 0

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.env.seed(seed)
        self.count = 0
        return self.env.reset()["state"].astype(np.float32), {}

    def step(self, action):
        action = np.asarray(action).reshape(self.act_steps, -1)
        raw = self.env.env
        active = float(raw.robot.current_c_pos[1]) < L3_Y
        total, succ, path = 0.0, False, []
        for a in action:
            obs, r, _, info = self.env.step(a)
            self.count += 1
            total += float(r)
            succ |= float(r) >= self.thr
            path.append(np.asarray(raw.prev_action[:2], np.float64).copy())
            if self.count >= self.max_episode_steps:
                break
        if self.reward_mode == "energy":
            total = -self.energy_scale * self.energy(np.stack(path)) if active else 0.0
        obs = obs["state"].astype(np.float32)
        done = self.count >= self.max_episode_steps
        info = {"chunk_success": bool(succ)}
        if done:
            info["terminal_observation"] = obs
        return obs, total, done, False, info

    def energy(self, path):
        """The select energy (scripts/exp21/avoid_guidance.py Steer.energy) of desired positions path (T, 2)."""
        e = 0.5 * np.sum((path[:, 0] - self.x_star) ** 2)
        if self.obstacle_weight > 0:
            dist = np.linalg.norm(path[:, None, :] - OBST_XY[None], axis=-1)
            e += self.obstacle_weight * 0.5 * np.sum(np.maximum(OBST_R + self.obstacle_margin - dist, 0.0) ** 2)
        return float(e)

    def close(self):
        return


def make_avoid_env_fn(cfg, rank):
    def _f():
        return AvoidChunkEnv(cfg.env_name, cfg.normalization_path, cfg.act_steps, cfg.obs_dim, cfg.env.max_episode_steps,
                             cfg.env.best_reward_threshold_for_success, rank=rank,
                             reward_mode=cfg.env.get("reward_mode", "task"),
                             energy_scale=cfg.env.get("energy_scale", 10.0),
                             obstacle_weight=cfg.env.get("obstacle_weight", 0.0),
                             obstacle_margin=cfg.env.get("obstacle_margin", 0.04))
    return _f
