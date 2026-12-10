"""steer.xT_blind: a fixed k > 0 agent that cannot see x_T.

Control for the robomimic step-3 result: with xT_inputs=auto the step-3 agent sees x_T (the start of the
base's own sample) and the step-0 agent does not. A blind step-3 agent has the step-0 agent's inputs, while
x_T still shapes its action through the sampler. Default behaviour (no flag) must not change.
"""

import os
import sys

import numpy as np
import pytest
import torch as th

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import adsrl  # noqa: E402,F401  (adds dsrl/dppo to sys.path)
from omegaconf import OmegaConf  # noqa: E402

import train_adsrl  # noqa: E402
from adsrl.agent import DSRLFixedK, SteerSACPolicy  # noqa: E402
from adsrl.base_policy import SteeredBasePolicy  # noqa: E402
from test_agent import agent_kwargs  # noqa: E402
from test_kick import A_R, H_R, OBS_R, base_model, make_env_r  # noqa: E402,F401  (base_model = fixture)


def r(**kw):
    return train_adsrl.resolve_xt_inputs(OmegaConf.create(kw))


def test_resolve_defaults_unchanged():
    assert r(mode="fixed", k=0) == "none"
    assert r(mode="fixed", k=3) == "actor_noise_critic"
    assert r(mode="fixed", k=0, xT_inputs="actor_noise_critic") == "actor_noise_critic"
    assert r(mode="fixed", k=0, param="kick") == "actor_noise_critic"
    with pytest.raises(AssertionError, match="requires fixed k=0"):
        r(mode="fixed", k=3, xT_inputs="none")
    with pytest.raises(AssertionError, match="requires fixed k=0"):
        r(mode="fixed", k=3, xT_inputs="none", xT_blind=False)


def test_resolve_blind():
    assert r(mode="fixed", k=3, xT_inputs="none", xT_blind=True) == "none"
    assert r(mode="fixed", k=3, xT_blind=True) == "actor_noise_critic"  # the flag alone changes nothing
    with pytest.raises(AssertionError, match="kick"):
        r(mode="fixed", k=3, param="kick", xT_inputs="none", xT_blind=True)
    with pytest.raises(AssertionError, match="requires fixed k=0"):
        r(mode="adaptive", k=0, xT_inputs="none", xT_blind=True)


def make(base_model, k, xt, allow=None):
    steered = SteeredBasePolicy(base_model, OBS_R, H_R, A_R)
    th.manual_seed(0)
    np.random.seed(0)
    kw = agent_kwargs(steered, horizon=H_R, act_dim=A_R)
    kw["policy_kwargs"] = {**kw["policy_kwargs"], "xt_inputs": xt, "state_dim": OBS_R}
    if allow is not None:
        kw["allow_blind_xt"] = allow
    return DSRLFixedK(SteerSACPolicy, make_env_r(), k=k, **kw), steered


def test_agent_rejects_blind_k3_by_default(base_model):
    with pytest.raises(AssertionError, match="only valid at fixed k=0"):
        make(base_model, 3, "none")
    with pytest.raises(AssertionError, match="only valid at fixed k=0"):
        make(base_model, 3, "none", allow=False)


def test_blind_k3_networks_ignore_xt_sampler_uses_it(base_model):
    agent, steered = make(base_model, 3, "none", allow=True)
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((5, agent.observation_space.shape[0])).astype(np.float32)
    obs2 = obs.copy()
    obs2[:, OBS_R:] = rng.standard_normal((5, obs.shape[1] - OBS_R))  # same s, different x_T
    o1, o2 = th.as_tensor(obs), th.as_tensor(obs2)
    w = th.as_tensor(rng.uniform(-1, 1, (5, agent.action_space.shape[0])).astype(np.float32))
    with th.no_grad():
        assert th.allclose(agent.actor(o1, deterministic=True), agent.actor(o2, deterministic=True))
        for q1, q2 in zip(agent.critic_noise(o1, w), agent.critic_noise(o2, w)):
            assert th.allclose(q1, q2)
        for q1, q2 in zip(agent.critic(o1, w), agent.critic(o2, w)):
            assert th.allclose(q1, q2)
    # at k = 3 the decoded action still depends on x_T
    assert not th.allclose(steered(obs, 3, w.numpy()), steered(obs2, 3, w.numpy()))
    agent.learn(total_timesteps=20)  # trains end to end


def test_seeing_k3_actor_uses_xt(base_model):
    """Reference: the default step-3 agent (actor_noise_critic) does react to x_T."""
    agent, _ = make(base_model, 3, "actor_noise_critic")
    rng = np.random.default_rng(0)
    obs = rng.standard_normal((5, agent.observation_space.shape[0])).astype(np.float32)
    obs2 = obs.copy()
    obs2[:, OBS_R:] = rng.standard_normal((5, obs.shape[1] - OBS_R))
    with th.no_grad():
        assert not th.allclose(agent.actor(th.as_tensor(obs), deterministic=True),
                               agent.actor(th.as_tensor(obs2), deterministic=True))
