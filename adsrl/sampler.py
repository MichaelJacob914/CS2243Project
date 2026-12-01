"""Deterministic DDIM sampler for DPPO diffusion policies, with steering at a chosen step.

Matches the math of `DiffusionEval.p_mean_var` (deterministic=True, i.e. eta=0) and
`DiffusionModel.forward` (dsrl/dppo/model/diffusion/{diffusion,diffusion_eval}.py) op for op,
so k=0 reproduces upstream DSRL exactly.

Indexing (after upstream's flip, j = 0..K-1 runs from noisiest to cleanest):
    ddim_t[j]           diffusion timestep fed to the network at step j
    ddim_alphas[j]      alpha-bar of the *input* x at step j       (= alphas_cumprod[ddim_t[j]])
    ddim_alphas_prev[j] alpha-bar of the *output* of step j        (= ddim_alphas[j+1], 1.0 for j=K-1)

Steering at k: the input to step k is
    x = sqrt(ddim_alphas[k]) * x0_hat_{k-1} + sqrt(1 - ddim_alphas[k]) * w,
which is exactly the step k-1 DDIM update with its eps_hat replaced by w (since
ddim_alphas_prev[k-1] == ddim_alphas[k]). That is how it is implemented here, so passing
w = eps_hat_{k-1} reproduces unsteered DDIM bit for bit. For k=0, x = w (x_T is replaced).

Kick parameterization (``kick=True``, config steer.param=kick): w is a perturbation added to the
implied noise eps_hat_k, the noise that keeps the sampler on the unsteered trajectory from x_T:
eps_hat_k = eps_hat_{k-1} of the unsteered run for k >= 1 (the steps before k are unsteered, so this is
the eps the loop computes at step k-1) and eps_hat_0 = x_T. The injected noise is eps_hat_k + w, so
w = 0 gives the unsteered DDIM action bit for bit at every k.
"""

from __future__ import annotations

import torch
from torch import Tensor


def num_ddim_steps(model) -> int:
    """Number of DDIM steps K of a DPPO DiffusionModel."""
    assert model.use_ddim, "steered_ddim_sample requires a DDIM model (use_ddim=True)."
    return int(model.ddim_t.shape[0])


def _network(model):
    # DiffusionEval uses `self.actor` (same module as `self.network` when not fine-tuned).
    return getattr(model, "actor", model.network)


def _extract(a: Tensor, idx: Tensor, x_shape) -> Tensor:
    # Same as dppo model.diffusion.sampling.extract
    b = idx.shape[0]
    return a.gather(-1, idx).reshape(b, *((1,) * (len(x_shape) - 1)))


def ddim_step(model, x: Tensor, j: int, cond: dict):
    """One deterministic DDIM step at loop index j.

    Returns (mu, x0_hat, eps_hat, alpha_prev, dir_coef), where mu = sqrt(alpha_prev) * x0_hat
    + dir_coef * eps_hat is the next sample (before any final-action clip). x0_hat is the
    clamped clean estimate and eps_hat the epsilon recomputed from it, exactly as upstream.
    """
    B = x.shape[0]
    device = x.device
    t_b = torch.full((B,), int(model.ddim_t[j]), device=device, dtype=torch.long)
    index_b = torch.full((B,), j, device=device, dtype=torch.long)

    noise = _network(model)(x, t_b, cond=cond)
    alpha = _extract(model.ddim_alphas, index_b, x.shape)
    alpha_prev = _extract(model.ddim_alphas_prev, index_b, x.shape)
    sqrt_one_minus_alpha = _extract(model.ddim_sqrt_one_minus_alphas, index_b, x.shape)
    x_recon = (x - sqrt_one_minus_alpha * noise) / (alpha**0.5)
    if model.denoised_clip_value is not None:
        x_recon = x_recon.clamp(-model.denoised_clip_value, model.denoised_clip_value)
        noise = (x - alpha ** (0.5) * x_recon) / sqrt_one_minus_alpha
    if model.eps_clip_value is not None:
        noise = noise.clamp(-model.eps_clip_value, model.eps_clip_value)

    # eta = 0 (deterministic). Same expression as DiffusionEval.p_mean_var.
    etas = torch.zeros((B, 1, 1), device=device)
    sigma = (etas * ((1 - alpha_prev) / (1 - alpha) * (1 - alpha / alpha_prev)) ** 0.5).clamp(
        min=1e-10
    )
    dir_coef = (1.0 - alpha_prev - sigma**2).clamp(min=0).sqrt()
    mu = (alpha_prev**0.5) * x_recon + dir_coef * noise
    return mu, x_recon, noise, alpha_prev, dir_coef


def steered_ddim_sample(
    model,
    cond: dict,
    x_T: Tensor,
    k,
    w: Tensor,
    return_x0: bool = False,
    kick: bool = False,
):
    """Deterministic DDIM from x_T, with the step-k input re-noised by w (or by eps_hat_k + w if kick).

    Args:
        model: DPPO DiffusionModel / DiffusionEval with use_ddim=True.
        cond: dict with "state" of shape (B, obs_dim) or (B, To, obs_dim).
        x_T: (B, H, A) initial noise.
        k: (B,) LongTensor (or int) of steering steps in [0, K-1].
        w: (B, H, A) steering noise.
        return_x0: also return x0_hat from every step, shape (B, K, H, A).
        kick: w is a perturbation of the implied noise eps_hat_k (x_T at k=0) instead of the noise.

    Returns:
        actions (B, H, A) [, x0_all (B, K, H, A)]
    """
    K = num_ddim_steps(model)
    B = x_T.shape[0]
    device = model.ddim_alphas.device
    x_T = x_T.to(device)
    w = w.to(device).reshape(x_T.shape)
    if not torch.is_tensor(k):
        k = torch.full((B,), int(k), dtype=torch.long)
    k = k.to(device=device, dtype=torch.long).reshape(B)
    if bool(((k < 0) | (k >= K)).any()):
        raise ValueError(f"k must be in [0, {K - 1}], got {k.tolist()}")
    k_b = k.view(B, *((1,) * (x_T.dim() - 1)))

    x = torch.where(k_b == 0, x_T + w if kick else w, x_T)
    x0_all = []
    for j in range(K):
        mu, x0, eps, alpha_prev, dir_coef = ddim_step(model, x, j, cond)
        if return_x0:
            x0_all.append(x0)
        # Steering at step k == j+1: replace this transition's eps_hat by w.
        # Always computed (no data-dependent branch, so the loop stays graph-capturable).
        mu_w = (alpha_prev**0.5) * x0 + dir_coef * (eps + w if kick else w)
        mu = torch.where(k_b == (j + 1), mu_w, mu)
        x = mu
        if model.final_action_clip_value is not None and j == K - 1:
            x = torch.clamp(x, -model.final_action_clip_value, model.final_action_clip_value)
    if return_x0:
        return x, torch.stack(x0_all, dim=1)
    return x


def steered_ddim_sample_multi(
    model,
    cond: dict,
    x_T: Tensor,
    ks,
    ws: Tensor,
    masks=None,
    kicks=None,
    return_x0: bool = False,
):
    """Deterministic DDIM from x_T with M injections per sample (a generalization of steered_ddim_sample).

    Injection m acts at step ks[:, m] in [0, K] on the action dims where masks[m] is True:
        ks < K  : the noise entering step ks is ws[:, m] (kicks[m]: eps_hat_k + ws[:, m]), exactly as in
                  steered_ddim_sample; the other dims keep the model's own noise (x_T at step 0).
        ks == K : ws[:, m] is added to the final action, before the final clip. This is an action-space
                  residual (the "after the last step" end of the range; kicks[m] makes no difference there).
    So one call covers a single injection (M = 1), an early plus a late injection (M = 2), different steps for
    different action dims (M = 2 with complementary masks), and residual RL (ks = K).
    Where two injections address the same step and dim, the later one (larger m) wins.
    With M = 1, no mask and ks < K the result equals steered_ddim_sample bit for bit.

    Args:
        ks: (B, M) or (M,) integers in [0, K].
        ws: (B, M, H, A) noises, already scaled by the caller.
        masks: None (all dims), or bool (M, H, A) / (B, M, H, A).
        kicks: None (all False) or M bools.
        return_x0: also return x0_hat from every step, shape (B, K, H, A).
    """
    K = num_ddim_steps(model)
    B = x_T.shape[0]
    device = model.ddim_alphas.device
    x_T = x_T.to(device)
    ks = torch.as_tensor(ks, dtype=torch.long).to(device)
    if ks.dim() == 1:
        ks = ks.unsqueeze(0).expand(B, -1)
    assert ks.dim() == 2 and ks.shape[0] == B, ks.shape
    M = ks.shape[1]
    if bool(((ks < 0) | (ks > K)).any()):
        raise ValueError(f"ks must be in [0, {K}], got {ks.tolist()}")
    ws = ws.to(device).reshape(B, M, *x_T.shape[1:])
    kicks = [False] * M if kicks is None else [bool(v) for v in kicks]
    assert len(kicks) == M, (len(kicks), M)
    if masks is not None:
        masks = torch.as_tensor(masks, dtype=torch.bool).to(device)
        if masks.dim() == x_T.dim():  # (M, H, A)
            masks = masks.unsqueeze(0).expand(B, *masks.shape)
        assert masks.shape == ws.shape, (masks.shape, ws.shape)
    one = (B,) + (1,) * (x_T.dim() - 1)

    def sel(m: int, step: int) -> Tensor:
        """Where injection m acts at `step`: (B, 1, 1) without masks, (B, H, A) with."""
        s = (ks[:, m] == step).view(one)
        return s if masks is None else s & masks[:, m]

    x = x_T
    for m in range(M):
        x = torch.where(sel(m, 0), x_T + ws[:, m] if kicks[m] else ws[:, m], x)
    x0_all = []
    for j in range(K):
        mu, x0, eps, alpha_prev, dir_coef = ddim_step(model, x, j, cond)
        if return_x0:
            x0_all.append(x0)
        if j < K - 1:
            # Injection at step j+1: replace this transition's eps_hat (same expression as steered_ddim_sample).
            for m in range(M):
                mu_w = (alpha_prev**0.5) * x0 + dir_coef * (eps + ws[:, m] if kicks[m] else ws[:, m])
                mu = torch.where(sel(m, j + 1), mu_w, mu)
            x = mu
        else:
            # After the last step dir_coef is 0, so a noise has no effect; step K is an additive residual instead.
            x = mu
            for m in range(M):
                x = torch.where(sel(m, K), mu + ws[:, m], x)
            if model.final_action_clip_value is not None:
                x = torch.clamp(x, -model.final_action_clip_value, model.final_action_clip_value)
    if return_x0:
        return x, torch.stack(x0_all, dim=1)
    return x


def injection_gain(model, k: int) -> float:
    """Factor by which a unit noise injected at step k enters the sample: sqrt(1 - alpha_bar) of the input of
    step k (1.0 at k = 0 up to rounding, small at late steps), and 1.0 at k = K (additive residual). A noise
    scale c at step k therefore perturbs the sample by c * injection_gain(model, k) before the remaining steps."""
    K = num_ddim_steps(model)
    if not 0 <= k <= K:
        raise ValueError(f"k must be in [0, {K}], got {k}")
    return 1.0 if k == K else float((1.0 - model.ddim_alphas[k]) ** 0.5)
