"""Test-time gradient guidance of DPPO diffusion policies (DDIM, robomimic) at chosen denoising steps (exp20), the
DDIM counterpart of adsrl_pi0/guidance.py (OmniGuide, Song et al., arXiv 2603.10052, Eq. 3 and 5).

DPPO convention (adsrl/sampler.py): j = 0 .. K-1 runs from noisiest to cleanest; step j maps x_j to
mu_j = sqrt(abar_prev_j) x0_hat_j + dir_j eps_hat_j. OmniGuide's guided update A <- A + delta (v - lambda clip(grad L))
(delta = 1/K, the step size of the K-step sampler) becomes

    x_{j+1} = mu_j - (lambda / K) clip(grad_{x_j} L(x0_tilde_j(x_j)))     at the steps where guide_mask[j] is true,

with x0_tilde_j = (x_j - sqrt(1 - abar_j) eps_theta(x_j, t_j)) / sqrt(abar_j), the network's clean estimate before
DPPO's x0 clamp (the clamp would zero the gradient wherever the estimate saturates; the energy clips the actions to
[-1, 1] itself, as the pi0.5 energy does). The gradient goes through the network (full Jacobian, autograd).
clip(g, alpha) scales each sample's gradient to L2 norm <= alpha. With guide_mask all false (or lambda = 0) this is
steered_ddim_sample's unsteered DDIM, op for op (gate: scripts/exp19/robomimic_gate.py).

Energy (end-effector attractor; robosuite OSC_POSE delta position actions): for each arm r, the executed chunk's
position actions (env units after the policy's action unnormalization, clipped to [-1, 1]) are integrated from the
arm's current end-effector position with a position scale fitted in the gate (realized / nominal displacement):
    X_t = p_eef + pos_scale * sum_{s<=t} clip(a_s[pos dims of r]),   L = 0.5 sum_r active_r sum_t ||X_t - x*_r||^2.
"""

from __future__ import annotations

import torch

from adsrl.sampler import _extract, _network, ddim_step, num_ddim_steps


def unnormalize_fn(action_min, action_max):
    """Model-space actions in [-1, 1] -> env units (DPPO's RobomimicLowdimWrapper.unnormalize_action)."""
    lo = torch.as_tensor(action_min, dtype=torch.float32)
    hi = torch.as_tensor(action_max, dtype=torch.float32)
    return lambda a: (a + 1) / 2 * (hi.to(a.device) - lo.to(a.device)) + lo.to(a.device)


def attractor_energy(a_model, unnorm, eef, target, active, pos_dims, pos_scale):
    """Per-sample energy (B,). a_model (B, H, A) model-space chunk; eef, target (B, R, 3) per arm; active (B, R);
    pos_dims: list of R index triples into the action; pos_scale: float or (R,) per arm."""
    a = torch.clamp(unnorm(a_model), -1.0, 1.0)
    e = 0.0
    for r, dims in enumerate(pos_dims):
        s = pos_scale[r] if hasattr(pos_scale, "__len__") else pos_scale
        X = eef[:, r, None, :] + s * torch.cumsum(a[:, :, dims], dim=1)
        e = e + 0.5 * ((X - target[:, r, None, :]) ** 2).sum(dim=(1, 2)) * active[:, r]
    return e


def x0_unclamped(model, x, j, cond):
    """The network's clean estimate at step j before DPPO's x0 clamp (differentiable in x)."""
    B = x.shape[0]
    t_b = torch.full((B,), int(model.ddim_t[j]), device=x.device, dtype=torch.long)
    index_b = torch.full((B,), j, device=x.device, dtype=torch.long)
    noise = _network(model)(x, t_b, cond=cond)
    alpha = _extract(model.ddim_alphas, index_b, x.shape)
    s1m = _extract(model.ddim_sqrt_one_minus_alphas, index_b, x.shape)
    return (x - s1m * noise) / alpha**0.5


def guided_ddim_sample(model, cond, x_T, guide_mask, lam, alpha, energy_fn, renoise_k=None, renoise_w=None):
    """Guided deterministic DDIM. guide_mask: K bools; energy_fn(a_model (B, H, A)) -> (B,) energies.
    Optional re-noise event (exp24 select-then-guide): renoise_k (B,) steps (-1 = none), renoise_w (B, H, A); the step-k
    transition's eps_hat is replaced by renoise_w on both the guided and the unguided path, exactly as
    steered_ddim_sample does (k = 0 replaces x_T). Without it the sampler is unchanged.
    Returns (guided actions, unguided actions from the same x_T, summed norm of the applied guidance (B,))."""
    K = num_ddim_steps(model)
    assert len(guide_mask) == K, (len(guide_mask), K)
    if renoise_k is not None:
        rk = renoise_k.to(x_T.device).view(-1, *((1,) * (x_T.dim() - 1)))
        renoise_w = renoise_w.to(x_T.device)
        x_T = torch.where(rk == 0, renoise_w, x_T)
    x_g = x_T.clone()
    x_u = x_T.clone()
    applied = torch.zeros(x_T.shape[0], device=x_T.device)
    clip = model.final_action_clip_value
    for j in range(K):
        with torch.no_grad():
            su = ddim_step(model, x_u, j, cond)
            sg = ddim_step(model, x_g, j, cond) if bool(guide_mask[:j + 1].any()) else su
            mu_u, mu_g = su[0], sg[0]
            if renoise_k is not None:
                mu_u = torch.where(rk == j + 1, su[3] ** 0.5 * su[1] + su[4] * renoise_w, mu_u)
                mu_g = torch.where(rk == j + 1, sg[3] ** 0.5 * sg[1] + sg[4] * renoise_w, mu_g)
        if guide_mask[j] and lam != 0:
            with torch.enable_grad():
                x = x_g.detach().requires_grad_(True)
                g = torch.autograd.grad(energy_fn(x0_unclamped(model, x, j, cond)).sum(), x)[0]
            norm = g.flatten(1).norm(dim=1).view(-1, *([1] * (g.dim() - 1)))
            push = (lam / K) * g * torch.clamp(alpha / norm.clamp(min=1e-12), max=1.0)
            mu_g = mu_g - push
            applied = applied + push.flatten(1).norm(dim=1)
        x_g, x_u = mu_g, mu_u
        if clip is not None and j == K - 1:
            x_g, x_u = x_g.clamp(-clip, clip), x_u.clamp(-clip, clip)
    return x_g.detach(), x_u, applied
