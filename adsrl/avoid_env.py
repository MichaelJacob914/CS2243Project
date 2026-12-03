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
"""
import time

import gymnasium
import numpy as np
from gymnasium import spaces


class AvoidChunkEnv(gymnasium.Env):
    def __init__(self, env_id, normalization_path, act_steps, obs_dim, max_episode_steps, success_threshold, rank=0):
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
        total, succ = 0.0, False
        for a in action:
            obs, r, _, info = self.env.step(a)
            self.count += 1
            total += float(r)
            succ |= float(r) >= self.thr
            if self.count >= self.max_episode_steps:
                break
        obs = obs["state"].astype(np.float32)
        done = self.count >= self.max_episode_steps
        info = {"chunk_success": bool(succ)}
        if done:
            info["terminal_observation"] = obs
        return obs, total, done, False, info

    def close(self):
        return


def make_avoid_env_fn(cfg, rank):
    def _f():
        return AvoidChunkEnv(cfg.env_name, cfg.normalization_path, cfg.act_steps, cfg.obs_dim, cfg.env.max_episode_steps,
                             cfg.env.best_reward_threshold_for_success, rank=rank)
    return _f
