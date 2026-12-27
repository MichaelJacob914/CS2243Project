"""GR00T N1.5 with the agent's noise injected at flow step k, and the agent's observation features.

GR00T's flow head (flow_matching_action_head.get_action): t_j = j / N for j = 0..N-1 (t = 0 is noise, t = 1 is data),
x_{j+1} = x_j + v_j / N with v the predicted velocity (a - eps), N = 4. From one velocity evaluation at (x_j, t_j):
    clean estimate  a_hat_j = x_j + (1 - t_j) v_j
Steering at k (the adsrl_pi0 re-noising, in GR00T's time direction):
    k = 0 : x_0 = w                                       (DSRL: the initial noise is the agent's)
    k > 0 : x_k = (1 - t_k) w + t_k a_hat_{k-1}           (x_T = the noise of steps j < k)
Since x_{j+1} = (1 - t_{j+1}) eps_hat_j + t_{j+1} a_hat_j with eps_hat_j = x_j - t_j v_j, w = eps_hat_{k-1} reproduces
the unsteered sample. x_T and w are full (16, 32) noises; how the agent's action becomes w is decided by the caller
(lowfreq_noise). The loop body is upstream's, line for line.

Features for the agent (computed once per chunk, from the same backbone pass that conditions the action head): the
mean over tokens of the processed vision-language features (2048-d) and the normalized, padded proprio state (64-d).
"""

from __future__ import annotations

import numpy as np
import torch

from adsrl_gr00t.env import LANG_KEY

NUM_STEPS = 4
NOISE_DIM = 32
HORIZON = 16
FEATURE_DIM = 2048 + 64
N_REAL = 12  # real action channels of panda_omron (3 + 3 + 1 + 4 + 1); GR00T pads to 32 at the end


def dct_basis(n: int, m: int):
    """First m orthonormal DCT-II vectors over n steps, (n, m) (adsrl_pi0.rollout.dct_basis)."""
    t = np.arange(n)[:, None] + 0.5
    j = np.arange(m)[None, :]
    b = np.sqrt(2.0 / n) * np.cos(np.pi * t * j / n)
    b[:, 0] = 1.0 / np.sqrt(n)
    return b


def lowfreq_noise(x_T, z, m: int):
    """adsrl_pi0.rollout.lowfreq_noise with GR00T's N_REAL: for each real channel c, w[:, c] = B z_c + (I - B B^T)
    x_T[:, c] (B = first m DCT vectors over the horizon); padding channels keep x_T. x_T (..., 16, 32), z (..., m * N_REAL)
    mode-major. z ~ N(0, I) independent of x_T gives w ~ iid N(0, I), the base policy's noise."""
    x_T = np.asarray(x_T, np.float32)
    b = dct_basis(x_T.shape[-2], m).astype(np.float32)
    z = np.asarray(z, np.float32).reshape(*x_T.shape[:-2], m, N_REAL)
    real = x_T[..., :N_REAL]
    coef = np.einsum("tj,...tc->...jc", b, real)
    w = x_T.copy()
    w[..., :N_REAL] = real + np.einsum("tj,...jc->...tc", b, z - coef)
    return w


class SteeredGr00t:
    # the interface train_adsrl_gr00t.py reads (also adsrl_pi0.robocasa.SteeredPi05RoboCasa); a chunk runs whole
    NUM_STEPS, HORIZON, NOISE_DIM, N_REAL, FEATURE_DIM, EXEC_STEPS = NUM_STEPS, HORIZON, NOISE_DIM, N_REAL, FEATURE_DIM, HORIZON

    def __init__(self, model_path: str, device: str = "cuda"):
        from gr00t.experiment.data_config import DATA_CONFIG_MAP
        from gr00t.model.policy import Gr00tPolicy

        cfg = DATA_CONFIG_MAP["panda_omron"]
        self.policy = Gr00tPolicy(model_path=model_path, modality_config=cfg.modality_config(),
                                  modality_transform=cfg.transform(), embodiment_tag="new_embodiment",
                                  denoising_steps=NUM_STEPS, device=device)
        self.head = self.policy.model.action_head
        assert self.head.num_inference_timesteps == NUM_STEPS
        assert (self.head.config.action_horizon, self.head.config.action_dim) == (HORIZON, NOISE_DIM)
        self.device = device

    @staticmethod
    def _stack(obs_list):
        return {k: (np.array([o[k] for o in obs_list]) if k == LANG_KEY else np.stack([o[k] for o in obs_list]))
                for k in obs_list[0]}

    @torch.no_grad()
    def encode(self, obs_list):
        """Backbone pass for a batch of env observations. Returns (ctx, features (B, FEATURE_DIM) float32 numpy);
        ctx holds what `sample` needs (vision-language embeddings, state features, embodiment id)."""
        from gr00t.model.policy import COMPUTE_DTYPE

        model, head = self.policy.model, self.head
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
            bb_in, action_in = model.prepare_input(self.policy.apply_transforms(self._stack(obs_list)))
            bb = head.process_backbone_output(model.backbone(bb_in))
            vl = bb.backbone_features
            state_features = head.state_encoder(action_in.state, action_in.embodiment_id)
        feat = torch.cat([vl.float().mean(1), action_in.state.float().flatten(1)], 1)
        ctx = dict(vl=vl, state_features=state_features, embodiment_id=action_in.embodiment_id)
        return ctx, feat.cpu().numpy()

    @torch.no_grad()
    def sample(self, ctx, x_T, k, w):
        """Euler flow sampling with x_T (B, 16, 32) for steps j < k and w (B, 16, 32) injected at step k (B,).
        Returns the unnormalized action dict, key -> (B, 16, d) numpy."""
        from gr00t.model.policy import COMPUTE_DTYPE

        head = self.head
        vl, state_features, embodiment_id = ctx["vl"], ctx["state_features"], ctx["embodiment_id"]
        B, dev, dtype = vl.shape[0], vl.device, vl.dtype
        full = lambda z: torch.as_tensor(np.asarray(z, np.float32), device=dev).view(B, HORIZON, NOISE_DIM)
        x_T, w = full(x_T), full(w)
        k = torch.as_tensor(np.asarray(k), device=dev).view(B, 1, 1)
        dt = 1.0 / NUM_STEPS
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=COMPUTE_DTYPE):
            actions = torch.where(k == 0, w, x_T).to(dtype)
            for t in range(NUM_STEPS):
                t_cont = t / float(NUM_STEPS)
                timesteps_tensor = torch.full(size=(B,), fill_value=int(t_cont * head.num_timestep_buckets),
                                              device=dev)
                action_features = head.action_encoder(actions, timesteps_tensor, embodiment_id)
                if head.config.add_pos_embed:
                    pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=dev)
                    action_features = action_features + head.position_embedding(pos_ids).unsqueeze(0)
                future_tokens = head.future_tokens.weight.unsqueeze(0).expand(B, -1, -1)
                sa_embs = torch.cat((state_features, future_tokens, action_features), dim=1)
                model_output = head.model(hidden_states=sa_embs, encoder_hidden_states=vl, timestep=timesteps_tensor)
                v = head.action_decoder(model_output, embodiment_id)[:, -HORIZON:]
                nxt = actions + dt * v
                if t + 1 < NUM_STEPS:  # re-noise the samples steered at step t + 1
                    t_next = (t + 1) / float(NUM_STEPS)
                    a_hat = actions.float() + (1 - t_cont) * v.float()
                    renoised = ((1 - t_next) * w + t_next * a_hat).to(dtype)
                    nxt = torch.where(k == t + 1, renoised, nxt)
                actions = nxt
        out = {key: np.asarray(v) for key, v in self.policy._get_unnormalized_action(actions.float()).items()}
        assert sum(v.shape[-1] for v in out.values()) == N_REAL, {key: v.shape for key, v in out.items()}
        return out
