"""Test-time gradient guidance of pi0 / pi0.5 at chosen flow steps (exp19), after OmniGuide (Song et al., CoRL 2026,
arXiv 2603.10052, Eq. 3 and 5), with the guidance applied at ONE flow step k or at every step.

openpi convention (see sampler.py): t = 1 noise -> 0 data, x_{j+1} = x_j + dt v_j with dt = -1/N, v = eps - a, clean
estimate a_hat_j = x_j - t_j v_j (OmniGuide's Tweedie estimate, Eq. 3, in this convention). OmniGuide's guided Euler
update A <- A + delta (v_omni - lambda clip(grad L)) with v_omni = -v and delta = |dt| becomes

    x_{j+1} = x_j + dt v_j - |dt| lambda clip(grad_{x_j} L(a_hat_j(x_j)))

applied at the steps where `guide_mask[j]` is true. The gradient goes through the velocity network (a_hat depends on
x_j through v_j), as in OmniGuide; `full_jacobian=False` uses d a_hat / d x_j = I instead (cheaper approximation).
clip(g, alpha) scales each sample's gradient to L2 norm <= alpha.

Energy (LIBERO end-effector attractor): the executed part of the chunk (first n_exec actions, env units after the
policy's action unnormalization) is integrated from the current end-effector position with robosuite OSC_POSE's
position scale times the fraction the arm realizes within a chunk (actions clipped to [-1, 1]):
    X_t = p_eef + pos_scale * sum_{s<=t} clip(a_s[:3]),  L = 0.5 * sum_t ||X_t - x*||^2 (zero where `active` is false).
The nominal OSC scale (0.05 m per unit action) overestimates the realized chunk displacement about 4x (gate
2026-12-03: direction cosine 0.99, realized / predicted 0.246 over 12 chunks), so pos_scale = 0.05 * 0.246.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from adsrl_pi0.sampler import NUM_STEPS, _velocity

OSC_POS_SCALE = 0.05  # robosuite OSC_POSE output_max for x, y, z (m per unit action), LIBERO's default controller
POS_SCALE = OSC_POS_SCALE * 0.246  # realized end-effector displacement per unit action within a chunk (gate fit)


def unnormalize_fn(norm_stats, use_quantiles: bool):
    """Model-space actions -> env units, the openpi Unnormalize transform for the "actions" key (differentiable)."""
    st = norm_stats["actions"]
    if use_quantiles:
        q01, q99 = jnp.asarray(st.q01, jnp.float32), jnp.asarray(st.q99, jnp.float32)
        return lambda x: (x + 1.0) / 2.0 * (q99[: x.shape[-1]] - q01[: x.shape[-1]] + 1e-6) + q01[: x.shape[-1]]
    mean, std = jnp.asarray(st.mean, jnp.float32), jnp.asarray(st.std, jnp.float32)
    return lambda x: x * (std[: x.shape[-1]] + 1e-6) + mean[: x.shape[-1]]


def ee_attractor_energy(a_model, unnorm, eef, target, active, n_exec: int, weight=None, pos_scale: float = POS_SCALE):
    """Per-sample energy (B,) of model-space chunks a_model (B, H, A): end-effector waypoints vs target (B, 3), with
    per-axis weights (B, 3) (None = all axes; (1, 1, 0) = horizontal only). pos_scale: m per unit action (RoboCasa: see
    scripts/exp38/robocasa_guidance.py --gate)."""
    a = jnp.clip(unnorm(a_model[:, :n_exec, :3]), -1.0, 1.0)
    X = eef[:, None, :] + pos_scale * jnp.cumsum(a, axis=1)
    w = jnp.ones_like(target) if weight is None else weight
    return 0.5 * jnp.sum(w[:, None, :] * (X - target[:, None, :]) ** 2, axis=(1, 2)) * active


def guided_sample_actions(model, observation, x_T, guide_mask, lam, alpha, eef, target, active, weight, unnorm,
                          n_exec: int, num_steps: int = NUM_STEPS, full_jacobian: bool = True,
                          pos_scale: float = POS_SCALE):
    """Guided openpi Euler sampler. guide_mask (num_steps,) bool; lam, alpha scalars; eef, target, weight (B, 3);
    active (B,).
    Returns (guided actions, unguided actions from the same x_T) in model space, and per-sample (energy of the
    guided chunk, energy of the unguided chunk, summed norm of the applied guidance)."""
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    x_T = jnp.asarray(x_T, jnp.float32)
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=make_attn_mask(prefix_mask, prefix_ar_mask),
                                      positions=positions)

    def velocity(x_t, time):
        return _velocity(model, observation, prefix_mask, kv_cache, x_t, time)

    def energy_sum(a_hat):
        return jnp.sum(ee_attractor_energy(a_hat, unnorm, eef, target, active, n_exec, weight, pos_scale))

    def guidance(x_t, time, v_t):
        if full_jacobian:
            g = jax.grad(lambda x: energy_sum(x - time * velocity(x, time)))(x_t)
        else:
            g = jax.grad(energy_sum)(x_t - time * v_t)
        norm = jnp.sqrt(jnp.sum(g**2, axis=(1, 2), keepdims=True))
        return g * jnp.minimum(1.0, alpha / jnp.maximum(norm, 1e-12))

    def step(j, carry):
        x_g, x_u, time, applied = carry  # time accumulated as in openpi (time <- time + dt, float32)
        v_g = velocity(x_g, time)
        push = jax.lax.cond(guide_mask[j], lambda: guidance(x_g, time, v_g), lambda: jnp.zeros_like(x_g))
        x_g = x_g + dt * v_g - abs(dt) * lam * push
        x_u = x_u + dt * velocity(x_u, time)
        return x_g, x_u, time + dt, applied + abs(dt) * lam * jnp.sqrt(jnp.sum(push**2, axis=(1, 2)))

    applied0 = jnp.zeros(x_T.shape[0], jnp.float32)
    x_g, x_u, _, applied = jax.lax.fori_loop(0, num_steps, step, (x_T, x_T, jnp.float32(1.0), applied0))
    e = lambda a: ee_attractor_energy(a, unnorm, eef, target, jnp.ones_like(active), n_exec, weight, pos_scale)  # noqa: E731
    return x_g, x_u, e(x_g), e(x_u), applied
