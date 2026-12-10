"""CPU tests for multi-task rollouts and the multi-task options of train_adsrl_pi0.py (no model, no simulator).

    python -m pytest -q -p no:cacheprovider tests/test_pi0_multitask.py
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import train_adsrl_pi0 as T  # noqa: E402  (light module: heavy imports live inside main())

from adsrl_pi0.rollout import run_episodes  # noqa: E402

H, D = 10, 32


class FakeMTVenv:
    """Env i runs task task_ids[i]; every episode lasts ep_chunks chunks and fails."""

    def __init__(self, task_ids, ep_chunks=2, n_init=5):
        self.task_ids = list(task_ids)
        self.n, self.max_steps, self.n_init_states = len(self.task_ids), 10 * ep_chunks, n_init
        self.resets = []  # (env, init index) in call order

    def _obs(self, s):
        return {"pi0": {"prompt": f"task {self.task_ids[s]}"}, "pixels": np.zeros((64, 64, 3), np.uint8),
                "state": np.zeros(8, np.float32)}

    def reset(self, ids, idx):
        self.resets += list(zip(ids, idx, strict=True))
        return [self._obs(s) for s in ids]

    def step_chunk(self, ids, actions):
        return [(self._obs(s), len(a), False) for s, a in zip(ids, actions, strict=True)]


class FakePi0:
    horizon, action_dim = H, D

    def __init__(self):
        self.prompts = []

    def tile(self, x):
        x = np.asarray(x, np.float32)
        x = x[:, None, :] if x.ndim == 2 else x
        return np.repeat(x, self.horizon, axis=1) if x.shape[1] == 1 else x

    def infer(self, obs_list, x_T, k, w):
        self.prompts.append([o["prompt"] for o in obs_list])
        return np.zeros((len(obs_list), H, 7), np.float32)

    def plan_feature(self, obs_list, x_T, k):
        return np.zeros((len(obs_list), H * 7), np.float32)


def act_zero(batch):
    B = batch["state"].shape[0]
    return np.zeros(B, np.int32), np.zeros((B, D), np.float32), None


def test_each_episode_runs_on_an_env_of_its_task():
    venv, pi0 = FakeMTVenv([5, 5, 7, 7, 9]), FakePi0()
    tasks = [5, 5, 5, 7, 7, 7, 7]
    init = list(range(len(tasks)))  # unique, so a reset identifies its episode
    eps, _ = run_episodes(venv, pi0, init, act_zero, 10, np.random.default_rng(0), tasks=tasks)
    assert sorted(e.init_idx for e in eps) == init
    assert all(e.task == tasks[e.init_idx] for e in eps)
    for env, i in venv.resets:
        assert venv.task_ids[env] == tasks[i]
    assert all(env != 4 for env, _ in venv.resets)  # no episode was queued for task 9
    for t in (5, 7):  # queue order is kept within a task
        started = [i for _, i in venv.resets if tasks[i] == t]
        assert started == sorted(started)
    # every policy call saw the prompt of the env's own task
    assert {p for call in pi0.prompts for p in call} == {"task 5", "task 7"}


def test_task_errors():
    venv = FakeMTVenv([5, 5, 7])
    with pytest.raises(ValueError, match="no env runs task"):
        run_episodes(venv, FakePi0(), [0, 1], act_zero, 10, np.random.default_rng(0), tasks=[5, 8])
    with pytest.raises(ValueError, match="tasks for"):
        run_episodes(venv, FakePi0(), [0, 1], act_zero, 10, np.random.default_rng(0), tasks=[5])


def test_one_task_given_as_tasks_matches_the_single_task_path():
    out = []
    for tasks in (None, [3] * 5):
        eps, _ = run_episodes(FakeMTVenv([3, 3, 3]), FakePi0(), [4, 0, 2, 1, 3], act_zero, 10,
                              np.random.default_rng(7), xt_full=True, tasks=tasks)
        out.append(eps)
    a, b = out
    assert [e.init_idx for e in a] == [e.init_idx for e in b]
    for ea, eb in zip(a, b, strict=True):
        assert len(ea.obs) == len(eb.obs)
        for oa, ob in zip(ea.obs, eb.obs, strict=True):
            np.testing.assert_array_equal(oa["x_T"], ob["x_T"])
    assert {e.task for e in a} == {-1} and {e.task for e in b} == {3}


MT = ["--suite", "libero_90", "--task_ids", "13", "14", "28", "--n_envs", "6"]


def test_parse_multi_task():
    a = T.parse(MT + ["--heldout_task_ids", "12", "77", "--steer.k", "3"])
    assert a.task_id is None and a.name == "pi0_mt13-14-28_ho12-77_k3_s0"
    assert T.parse(MT).name == "pi0_mt13-14-28_k0_s0"
    assert T.parse(["--task_id", "8"]).name == "pi0_t8_k0_s0"  # single-task names are unchanged
    for bad in ([],  # neither --task_id nor --task_ids
                MT + ["--task_id", "3"],
                ["--task_id", "3", "--heldout_task_ids", "4"],
                ["--task_ids", "13", "14", "28", "--n_envs", "8"],  # 8 envs for 3 tasks
                MT + ["--heldout_task_ids", "13"],  # trained on and held out
                ["--task_ids", "13", "13", "--n_envs", "2"],
                MT + ["--eval_stoch", "0", "--eval_det", "0"]):
        with pytest.raises(SystemExit):
            T.parse(bad)


def test_env_tasks():
    train, envs, evals = T.env_tasks(T.parse(MT + ["--heldout_task_ids", "12", "77"]))
    assert train == [13, 14, 28, 13, 14, 28]
    assert envs == train + [12, 12, 77, 77]
    assert evals == [13, 14, 28, 12, 77]
    assert T.env_tasks(T.parse(MT + ["--heldout_task_ids", "12", "--envs_per_heldout", "3"]))[1][6:] == [12] * 3
    assert T.env_tasks(T.parse(["--task_id", "8"])) == (None, None, None)


@pytest.mark.parametrize("deterministic", [False, True])
def test_run_eval_gives_every_task_the_same_init_states(deterministic):
    jax = pytest.importorskip("jax")

    class FakeAgent:
        rng = jax.random.PRNGKey(0)

        def get_rng(self):
            return self.rng

        def set_rng(self, r):
            self.rng = r

    a = T.parse(MT + ["--heldout_task_ids", "12", "77"])
    train, envs, evals = T.env_tasks(a)
    venv = FakeMTVenv(envs, n_init=5)
    eps = T.run_eval(venv, FakePi0(), FakeAgent(), act_zero, deterministic, seed=0, eval_index=0, eval_episodes=7,
                     query_freq=10, rollout_kw=T.rollout_kw(a), train_rng=None, tasks=evals)
    want = list(range(5)) if deterministic else [0, 1, 2, 3, 4, 0, 1]
    for t in evals:
        assert sorted(e.init_idx for e in eps if e.task == t) == sorted(want)
    assert len(eps) == len(want) * len(evals)
