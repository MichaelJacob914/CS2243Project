"""D3IL obstacle avoidance (the allenzren/d3il fork that DPPO uses) as a steering task with a choice of reward.

The end effector moves in a plane from the start, past three rows of obstacles, to a goal line. The last row has
four gaps (numbered 5-8 in the environment's ``mode_encoding``, from small x to large x). DPPO's pre-trained
policies M1/M2/M3 were trained on demonstrations that take two of those gaps (5 and 6, 5 and 7, 5 and 8), so the
frozen policy chooses between two routes.

Two kinds of reward on the same policy and the same states (``env.task``):

    route<m>   success = the goal line is crossed after passing the last row through gap m (m = 5..8).
               Which gap is a choice between the policy's modes.
    gate       success = the goal line is crossed after passing the last row within ``gate_tol`` of the centre of
               the gap that was taken, whichever it is. Where inside the gap is a matter of precision.
    goal       success = the goal line is crossed (the base task, for reference).

A collision, or leaving the workspace, fails the episode for good. The reward follows the robomimic convention
of this repo: 1 on every step once the episode has succeeded (latched), 0 before, minus ``reward_offset``; the
episode never terminates early, so AdsrlCallback counts a success when a whole chunk is rewarded.

Observations (4-d: last commanded xy, current xy) and actions (2-d xy step) are normalized to [-1, 1] with the
DPPO normalization file, exactly as DPPO's D3ilLowdimWrapper does.
"""

from __future__ import annotations

import fcntl
import os
import random
import time

import gym
import numpy as np
from gym import spaces

L3_GAP_CENTERS = {5: 0.275, 6: 0.425, 7: 0.575, 8: 0.725}  # x: wall 0.2 | obstacles 0.35, 0.5, 0.65 | wall 0.8
GOAL_Y = 0.4
X_BOUNDS = (0.2, 0.8)
TASKS = ("goal", "gate", "route5", "route6", "route7", "route8")


def _make_raw_env():
    """Create one ObstacleAvoidanceEnv. d3il writes temporary XML files next to its models while building the
    scene, and building many scenes at once fails (DPPO staggers its workers for the same reason), so creation is
    serialized with a file lock and retried."""
    from d3il_sim.utils.sim_path import d3il_path
    from gym_avoiding.envs import ObstacleAvoidanceEnv

    lock_path = os.path.join(os.path.dirname(d3il_path("./models/mj/robot/panda_rod_invisible.xml")), ".adsrl_init.lock")
    last = None
    for attempt in range(8):
        try:
            with open(lock_path, "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    return ObstacleAvoidanceEnv(render=False)
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
        except Exception as e:  # noqa: BLE001  (scene creation races raise various XML / file errors)
            last = e
            time.sleep(0.5 + random.random() * (attempt + 1))
    raise RuntimeError(f"could not create the avoidance env after 8 attempts: {last!r}")


class AvoidTaskEnv(gym.Env):
    def __init__(self, normalization_path: str, task: str = "route5", gate_tol: float = 0.02, reward_offset: float = 1.0):
        assert task in TASKS, f"env.task must be one of {TASKS}, got {task}"
        self.task, self.gate_tol, self.reward_offset = task, float(gate_tol), float(reward_offset)
        self.env = _make_raw_env()
        norm = np.load(normalization_path)
        self.obs_min, self.obs_max = norm["obs_min"].astype(np.float32), norm["obs_max"].astype(np.float32)
        self.action_min, self.action_max = norm["action_min"].astype(np.float32), norm["action_max"].astype(np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self._clear()

    def _clear(self):
        self.failed = False  # collision or out of the workspace: permanent
        self.succeeded = False  # latched
        self.gap = -1  # gap of the last row that was taken (5..8), -1 before the row
        self.gate_x = np.nan  # x when the last row was crossed
        self.gate_err = np.nan  # |gate_x - centre of that gap|

    def seed(self, seed=None):
        np.random.seed(seed)  # the scene is deterministic; kept for API compatibility

    def normalize_obs(self, obs):
        return (2 * ((obs - self.obs_min) / (self.obs_max - self.obs_min + 1e-6) - 0.5)).astype(np.float32)

    def unnormalize_action(self, action):
        return (np.asarray(action, np.float32) + 1) / 2 * (self.action_max - self.action_min) + self.action_min

    def reset(self, **kwargs):
        raw = self.env.reset()
        self._clear()
        return self.normalize_obs(np.asarray(raw, np.float32))

    def task_success(self, y: float) -> bool:
        if self.failed or y <= GOAL_Y or self.gap < 0:
            return False
        if self.task == "goal":
            return True
        if self.task == "gate":
            return bool(self.gate_err <= self.gate_tol)
        return self.gap == int(self.task[len("route"):])

    def step(self, action):
        raw, _, _, info = self.env.step(self.unnormalize_action(action))
        raw = np.asarray(raw, np.float32)
        x, y = float(raw[2]), float(raw[3])
        if self.env.collision or not (X_BOUNDS[0] <= x <= X_BOUNDS[1]):
            self.failed = True
        if self.gap < 0 and self.env.l3_passed:
            enc = np.asarray(info["mode_encoding"])
            hit = np.flatnonzero(enc[5:9])
            if hit.size:
                self.gap = 5 + int(hit[0])
                self.gate_x = x
                self.gate_err = abs(x - L3_GAP_CENTERS[self.gap])
        if not self.succeeded and self.task_success(y):
            self.succeeded = True
        reward = (1.0 if self.succeeded else 0.0) - self.reward_offset
        info = {"gap": self.gap, "gate_x": self.gate_x, "gate_err": self.gate_err, "failed": self.failed,
                "xy": (x, y), "mode_encoding": np.asarray(info["mode_encoding"]).copy()}  # fmt: skip
        return self.normalize_obs(raw), reward, False, info

    def render(self, **kwargs):
        raise NotImplementedError("the avoidance env runs without rendering")


def make_avoid_env(cfg):
    """One env for SubprocVecEnv, from cfg (cfg/adsrl/avoid_m*.yaml): normalization_path, env.task, env.gate_tol."""
    return AvoidTaskEnv(cfg.normalization_path, task=cfg.env.task, gate_tol=cfg.env.get("gate_tol", 0.02),
                        reward_offset=cfg.env.reward_offset)
