"""SmolVLA (lerobot 0.4.2, HuggingFaceVLA/smolvla_libero) with steering at flow step k (exp36, agenda item 3).

SmolVLA's sampler (lerobot VLAFlowMatching.sample_actions) uses openpi's convention: t = 1 is noise, t = 0 is data,
x_t = t * eps + (1 - t) * a, the network predicts v = eps - a, and N = 10 Euler steps x <- x + dt * v with dt = -1/N
and time accumulated in float32 (time <- time + dt). Steering at k is therefore the same as adsrl_pi0/sampler.py:
    k = 0 : x_0 = w                                   (x_T replaced: standard DSRL)
    k > 0 : x_k = t_k * w + (1 - t_k) * a_hat_{k-1},  a_hat_{k-1} = x_{k-1} - t_{k-1} * v_{k-1}
so w = eps_hat_{k-1} = x_{k-1} + (1 - t_{k-1}) v_{k-1} reproduces the unsteered sample. k is per sample.

Same interface as adsrl_pi0.sampler.SteeredPi0 (horizon, action_dim, num_steps, tile, sample_normalized, plan_feature,
infer), so adsrl_pi0.rollout.run_episodes and the exp15 windows code run unchanged. Observations are the dicts that
adsrl_pi0.env_plus.process_obs_smolvla puts under "pi0": 256 px agent-view and wrist images (already rotated 180
degrees, as lerobot's LiberoProcessorStep does), the 8-d state (eef pos, axis-angle, gripper qpos) and the prompt.
The policy's own pre/post-processors (tokenizer, MEAN_STD normalization) are loaded from the checkpoint.
"""

from __future__ import annotations

import numpy as np
import torch

REPO = "HuggingFaceVLA/smolvla_libero"
N_REAL = 7


def steered_sample_actions(model, images, img_masks, lang_tokens, lang_masks, state, x_T, k, w, num_steps,
                           feature_k: int | None = None):
    """Steered copy of lerobot VLAFlowMatching.sample_actions (no RTC). x_T, w: (B, H, A); k: (B,) long.
    feature_k > 0: return instead the clean estimate a_hat_{feature_k - 1} of the trajectory (adsrl_pi0's
    plain_features: what the steering at feature_k re-noises; pass k = num_steps so nothing is steered)."""
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks,
                                                                         state=state)
    from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    _, past_key_values = model.vlm_with_expert.forward(
        attention_mask=prefix_att_2d_masks, position_ids=prefix_position_ids, past_key_values=None,
        inputs_embeds=[prefix_embs, None], use_cache=model.config.use_cache, fill_kv_cache=True)
    bsize = state.shape[0]
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=state.device)
    time = torch.tensor(1.0, dtype=torch.float32, device=state.device)
    x_t = x_T.clone()
    a_hat = None
    sel = lambda j: (k == j)[:, None, None]  # noqa: E731
    for j in range(num_steps):
        if j == 0:
            x_t = torch.where(sel(0), w, x_t)
        else:
            x_t = torch.where(sel(j), time * w + (1 - time) * a_hat, x_t)
        v_t = model.denoise_step(x_t=x_t, prefix_pad_masks=prefix_pad_masks, past_key_values=past_key_values,
                                 timestep=time.expand(bsize))
        a_hat = x_t - time * v_t
        if feature_k is not None and j == feature_k - 1:
            return a_hat
        x_t = x_t + dt * v_t
        time = time + dt
    return x_t


class SteeredSmolVLA:
    def __init__(self, policy, preprocessor, postprocessor):
        self.policy = policy
        self.pre = preprocessor
        self.post = postprocessor
        self.num_steps = policy.config.num_steps
        self.horizon = policy.config.chunk_size
        self.action_dim = policy.config.max_action_dim
        self.device = next(policy.parameters()).device

    @classmethod
    def load_model(cls, name: str = "smolvla", device: str = "cuda"):
        assert name == "smolvla", name
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        policy = SmolVLAPolicy.from_pretrained(REPO).to(device).eval()
        pre, post = make_pre_post_processors(policy.config, pretrained_path=REPO,
                                             preprocessor_overrides={"device_processor": {"device": device}})
        return cls(policy, pre, post)

    def tile(self, x):
        x = np.asarray(x, np.float32)
        if x.ndim == 2:
            x = x[:, None, :]
        if x.shape[1] == 1:
            x = np.repeat(x, self.horizon, axis=1)
        assert x.shape[1:] == (self.horizon, self.action_dim), x.shape
        return x

    def prepare(self, obs_list):
        """Policy inputs: lerobot's preprocessor (tokenizer, state normalization) on the stacked batch."""
        img = lambda key: torch.from_numpy(np.stack([o[key] for o in obs_list])).permute(0, 3, 1, 2).float() / 255  # noqa: E731
        batch = {"observation.images.image": img("image"), "observation.images.image2": img("image2"),
                 "observation.state": torch.from_numpy(np.stack([o["state"] for o in obs_list])).float(),
                 "task": [o["prompt"] for o in obs_list]}
        batch = self.pre(batch)
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

        images, img_masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        return images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state

    @torch.no_grad()
    def sample_normalized(self, obs_list, x_T, k, w, feature_k: int | None = None):
        """(B, H, max_action_dim) actions in normalized model space (before unnormalization), and the padded state."""
        b = len(obs_list)
        images, img_masks, lang, lang_mask, state = self.prepare(obs_list)
        t = lambda x: torch.from_numpy(self.tile(x)).to(self.device)  # noqa: E731
        k = torch.from_numpy(np.broadcast_to(np.asarray(k, np.int64), (b,)).copy()).to(self.device)
        out = steered_sample_actions(self.policy.model, images, img_masks, lang, lang_mask, state, t(x_T), k, t(w),
                                     self.num_steps, feature_k)
        return out.float().cpu().numpy(), state

    def plan_feature(self, obs_list, x_T, k: int, n_real: int = N_REAL):
        """adsrl_pi0 plain_features: k = 0 the plain sample from x_T, k > 0 its clean estimate a_hat_{k-1}; real
        channels, normalized: (B, H * n_real)."""
        b = len(obs_list)
        out, _ = self.sample_normalized(obs_list, x_T, np.full(b, self.num_steps), x_T, feature_k=int(k) or None)
        return out[:, :, :n_real].reshape(len(obs_list), -1).astype(np.float32)

    def infer(self, obs_list, x_T, k, w):
        """(B, H, 7) env actions: steered sample, unpadded, unnormalized by the policy's postprocessor."""
        out, _ = self.sample_normalized(obs_list, x_T, k, w)
        act = torch.from_numpy(out[:, :, :self.policy.config.action_feature.shape[0]]).to(self.device)
        return self.post(act).float().cpu().numpy()
