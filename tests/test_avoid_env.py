"""Tests for adsrl/avoid_env.py (skipped when the D3IL avoidance env is not installed; see
scripts/chain/install_avoid.sh). The reward logic is tested without the simulator; one test steps the real env."""

import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

pytest.importorskip("gym_avoiding")
import adsrl  # noqa: E402,F401
from adsrl.avoid_env import GOAL_Y, L3_GAP_CENTERS, TASKS, AvoidTaskEnv  # noqa: E402
from adsrl.model_utils import abs_dsrl_path  # noqa: E402

NORM = abs_dsrl_path("./dppo/log/d3il/avoid_m1/normalization.npz")


def _bare(task, gate_tol=0.02):
    """An AvoidTaskEnv without a simulator, to test the success rules."""
    env = AvoidTaskEnv.__new__(AvoidTaskEnv)
    env.task, env.gate_tol, env.reward_offset = task, gate_tol, 1.0
    env._clear()
    return env


def test_success_rules():
    past, before = GOAL_Y + 0.01, GOAL_Y - 0.01
    for task in TASKS:
        env = _bare(task)
        assert not env.task_success(past)  # the last row was never crossed
        env.gap, env.gate_err = 5, 0.0
        assert not env.task_success(before)  # goal line not reached
        env.failed = True
        assert not env.task_success(past)  # a collision is final
    env = _bare("goal")
    env.gap, env.gate_err = 7, 0.05
    assert env.task_success(past)
    for g in (5, 6, 7, 8):
        env = _bare(f"route{g}")
        for taken in (5, 6, 7, 8):
            env.gap, env.gate_err = taken, 0.0
            assert env.task_success(past) == (taken == g)
    env = _bare("gate", gate_tol=0.02)
    env.gap = 6
    env.gate_err = 0.019
    assert env.task_success(past)
    env.gate_err = 0.021
    assert not env.task_success(past)
    assert sorted(L3_GAP_CENTERS) == [5, 6, 7, 8]


@pytest.mark.skipif(not os.path.exists(NORM), reason="avoid normalization file not downloaded")
def test_real_env_steps_and_latches():
    env = AvoidTaskEnv(NORM, task="goal")
    obs = env.reset()
    assert obs.shape == (4,) and obs.dtype == np.float32
    # normalization round trip of an action
    a = np.array([0.3, -0.2], np.float32)
    raw = env.unnormalize_action(a)
    back = 2 * (raw - env.action_min) / (env.action_max - env.action_min) - 1
    np.testing.assert_allclose(back, a, atol=1e-5)
    # push straight ahead (+y) at full speed: it should move forward; reward stays -1 until the goal line
    total, moved_y = 0.0, []
    for _ in range(60):
        obs, r, done, info = env.step(np.array([0.0, 1.0], np.float32))
        assert r in (-1.0, 0.0) and done is False
        total += r
        moved_y.append(info["xy"][1])
    assert moved_y[-1] > moved_y[0]
    if env.succeeded:  # once latched, every later step is rewarded
        _, r, _, _ = env.step(np.array([0.0, -1.0], np.float32))
        assert r == 0.0
    obs = env.reset()
    assert not env.succeeded and not env.failed and env.gap == -1
