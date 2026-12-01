"""CPU tests for steered_ddim_sample_multi, SteeredBasePolicy.call_multi and steer.param=sphere.

Same model variants as tests/test_sampler.py (random_can, random_k10, can_ckpt).
"""

import os
import sys

import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import adsrl  # noqa: E402,F401  (adds dsrl/dppo to sys.path)
from adsrl.base_policy import SteeredBasePolicy  # noqa: E402
from adsrl.sampler import (  # noqa: E402
    injection_gain,
    num_ddim_steps,
    steered_ddim_sample,
    steered_ddim_sample_multi,
)
from test_sampler import ATOL, B, _inputs, _plain_ddim, model  # noqa: E402,F401  (model is a fixture)


def _ks(k, m=1):
    return torch.full((B, m), int(k), dtype=torch.long)


@torch.no_grad()
@pytest.mark.parametrize("kick", [False, True])
def test_single_injection_equals_steered_ddim_sample(model, kick):
    cond, x_T, w = _inputs(model)
    K = num_ddim_steps(model)
    for kk in range(K):
        ref = steered_ddim_sample(model, cond, x_T, kk, w, kick=kick)
        out = steered_ddim_sample_multi(model, cond, x_T, _ks(kk), w[:, None], kicks=[kick])
        assert torch.equal(out, ref), f"k={kk} kick={kick}"
    # mixed k in one batch, and ks given as (M,) for a constant step
    k_mixed = torch.arange(B) % K
    ref = steered_ddim_sample(model, cond, x_T, k_mixed, w, kick=kick)
    out = steered_ddim_sample_multi(model, cond, x_T, k_mixed[:, None], w[:, None], kicks=[kick])
    assert torch.equal(out, ref)
    out = steered_ddim_sample_multi(model, cond, x_T, torch.tensor([3]), w[:, None], kicks=[kick])
    assert torch.equal(out, steered_ddim_sample(model, cond, x_T, 3, w, kick=kick))


@torch.no_grad()
def test_return_x0_matches(model):
    cond, x_T, w = _inputs(model)
    a_ref, x0_ref = steered_ddim_sample(model, cond, x_T, 2, w, return_x0=True)
    a, x0 = steered_ddim_sample_multi(model, cond, x_T, _ks(2), w[:, None], return_x0=True)
    assert torch.equal(a, a_ref) and torch.equal(x0, x0_ref)


@torch.no_grad()
def test_second_injection_with_zero_kick_is_a_noop(model):
    """A kick of 0 keeps the model's own noise, so (k1, w) + (k2, kick 0) equals the single injection (k1, w)."""
    cond, x_T, w = _inputs(model)
    K = num_ddim_steps(model)
    zero = torch.zeros_like(w)
    for k1, k2 in [(0, 3), (2, 5), (1, K - 1), (4, 2), (3, K)]:
        ref = steered_ddim_sample(model, cond, x_T, k1, w)
        ks = torch.tensor([k1, k2]).expand(B, 2)
        out = steered_ddim_sample_multi(model, cond, x_T, ks, torch.stack([w, zero], 1), kicks=[False, True])
        torch.testing.assert_close(out, ref, atol=ATOL, rtol=0, msg=f"k1={k1} k2={k2}")


@torch.no_grad()
def test_two_injections_differ_from_one_and_later_one_wins(model):
    cond, x_T, w = _inputs(model)
    g = torch.Generator().manual_seed(7)
    w2 = torch.randn(w.shape, generator=g)
    ks = torch.tensor([1, 5]).expand(B, 2)
    two = steered_ddim_sample_multi(model, cond, x_T, ks, torch.stack([w, w2], 1))
    assert not torch.allclose(two, steered_ddim_sample(model, cond, x_T, 1, w), atol=1e-4)
    assert not torch.allclose(two, steered_ddim_sample(model, cond, x_T, 5, w2), atol=1e-4)
    # same step twice: the later injection overrides the earlier one
    same = steered_ddim_sample_multi(model, cond, x_T, torch.tensor([4, 4]).expand(B, 2), torch.stack([w, w2], 1))
    assert torch.equal(same, steered_ddim_sample(model, cond, x_T, 4, w2))


@torch.no_grad()
def test_masks(model):
    cond, x_T, w = _inputs(model)
    K = num_ddim_steps(model)
    H, A = model.horizon_steps, model.action_dim
    plain, _, eps = _plain_ddim(model, cond, x_T)
    none = torch.zeros(1, H, A, dtype=torch.bool)
    full = torch.ones(1, H, A, dtype=torch.bool)
    part = torch.zeros(H, A, dtype=torch.bool)
    part[:, -1] = True  # e.g. the gripper dim
    part[0, 0] = True
    for kk in [0, 2, K - 1, K]:
        # all-False mask: nothing is injected
        out = steered_ddim_sample_multi(model, cond, x_T, _ks(kk), w[:, None], masks=none)
        torch.testing.assert_close(out, plain, atol=ATOL, rtol=0, msg=f"empty mask k={kk}")
        # all-True mask: same as no mask
        out = steered_ddim_sample_multi(model, cond, x_T, _ks(kk), w[:, None], masks=full)
        assert torch.equal(out, steered_ddim_sample_multi(model, cond, x_T, _ks(kk), w[:, None]))
        # complementary masks at the same step with the same w: the full injection
        ks2 = _ks(kk, 2)
        out = steered_ddim_sample_multi(model, cond, x_T, ks2, torch.stack([w, w], 1), masks=torch.stack([part, ~part]))
        torch.testing.assert_close(out, steered_ddim_sample_multi(model, cond, x_T, _ks(kk), w[:, None]), atol=ATOL, rtol=0)
    # partial mask at step k < K: unmasked dims keep the model's own noise (x_T at k=0, eps_hat_{k-1} after)
    for kk in [0, 3]:
        own = x_T if kk == 0 else eps[kk - 1]
        ref = steered_ddim_sample(model, cond, x_T, kk, torch.where(part, w, own))
        out = steered_ddim_sample_multi(model, cond, x_T, _ks(kk), w[:, None], masks=part[None])
        torch.testing.assert_close(out, ref, atol=ATOL, rtol=0, msg=f"partial mask k={kk}")
    # per-sample masks (B, M, H, A)
    per = torch.zeros(B, 1, H, A, dtype=torch.bool)
    per[::2] = True
    out = steered_ddim_sample_multi(model, cond, x_T, _ks(2), w[:, None], masks=per)
    ref = steered_ddim_sample(model, cond, x_T, 2, w)
    torch.testing.assert_close(out[::2], ref[::2], atol=ATOL, rtol=0)
    torch.testing.assert_close(out[1::2], plain[1::2], atol=ATOL, rtol=0)


@torch.no_grad()
def test_step_K_is_an_additive_residual(model):
    cond, x_T, w = _inputs(model)
    K = num_ddim_steps(model)
    # unclipped final sample of the unsteered chain
    x = x_T
    for j in range(K):
        from adsrl.sampler import ddim_step

        x, _, _, _, _ = ddim_step(model, x, j, cond)
    ref = x + 0.1 * w
    if model.final_action_clip_value is not None:
        ref = ref.clamp(-model.final_action_clip_value, model.final_action_clip_value)
    out = steered_ddim_sample_multi(model, cond, x_T, _ks(K), 0.1 * w[:, None])
    torch.testing.assert_close(out, ref, atol=ATOL, rtol=0)
    out_kick = steered_ddim_sample_multi(model, cond, x_T, _ks(K), 0.1 * w[:, None], kicks=[True])
    assert torch.equal(out, out_kick)
    # early injection plus a residual: the residual is added to the steered action
    ks = torch.tensor([2, K]).expand(B, 2)
    both = steered_ddim_sample_multi(model, cond, x_T, ks, torch.stack([w, 0.1 * w], 1))
    early = steered_ddim_sample(model, cond, x_T, 2, w)
    if model.final_action_clip_value is None:
        torch.testing.assert_close(both, early + 0.1 * w, atol=ATOL, rtol=0)
    with pytest.raises(ValueError):
        steered_ddim_sample_multi(model, cond, x_T, _ks(K + 1), w[:, None])
    with pytest.raises(ValueError):
        steered_ddim_sample(model, cond, x_T, K, w)  # the single-injection sampler stays limited to k < K


def test_injection_gain(model):
    K = num_ddim_steps(model)
    g = [injection_gain(model, k) for k in range(K + 1)]
    assert g[K] == 1.0 and 0.9 < g[0] <= 1.0
    assert all(g[i] > g[i + 1] for i in range(K - 1)), g  # shrinks toward the clean end
    assert g[K - 1] < 0.5


@torch.no_grad()
def test_call_multi_and_sphere(model):
    cond, x_T, w = _inputs(model)
    H, A = model.horizon_steps, model.action_dim
    K = num_ddim_steps(model)
    obs_aug = torch.cat([cond["state"], x_T.flatten(1)], dim=-1).numpy()
    pol = SteeredBasePolicy(model, model.obs_dim, H, A, w_scale=1.5)
    # call_multi with one injection == __call__ (same default scale)
    out = pol.call_multi(obs_aug, [3], w.flatten(1)[:, None].numpy())
    torch.testing.assert_close(out, pol(obs_aug, 3, w.flatten(1).numpy()), atol=ATOL, rtol=0)
    # explicit per-injection scales
    ws = torch.stack([w, w], 1)
    out = pol.call_multi(obs_aug, [1, K], ws, scales=[2.0, 0.05])
    ref = steered_ddim_sample_multi(model, cond, x_T, torch.tensor([1, K]), torch.stack([2.0 * w, 0.05 * w], 1))
    torch.testing.assert_close(out, ref, atol=ATOL, rtol=0)

    # sphere: only the direction of w matters; the decoded noise has norm w_scale * sqrt(D)
    D = H * A
    sph = SteeredBasePolicy(model, model.obs_dim, H, A, param="sphere")
    a1 = sph(obs_aug, 0, w.flatten(1).numpy())
    a2 = sph(obs_aug, 0, (0.01 * w).flatten(1).numpy())
    torch.testing.assert_close(a1, a2, atol=1e-5, rtol=0)
    unit = w / w.flatten(1).norm(dim=1).view(B, 1, 1)
    torch.testing.assert_close(a1, steered_ddim_sample(model, cond, x_T, 0, unit * D**0.5), atol=1e-5, rtol=0)
    sph2 = SteeredBasePolicy(model, model.obs_dim, H, A, param="sphere", w_scale=0.5)
    torch.testing.assert_close(sph2(obs_aug, 0, w.flatten(1).numpy()),
                               steered_ddim_sample(model, cond, x_T, 0, unit * 0.5 * D**0.5), atol=1e-5, rtol=0)
    with pytest.raises(ValueError):
        sph(obs_aug, 2, w.flatten(1).numpy())
