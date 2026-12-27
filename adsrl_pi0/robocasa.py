"""pi0.5 on RoboCasa365 (exp38, month plan R3) with steering at flow step k.

Policy: robocasa/robocasa365_checkpoints pi05_pretrain_human300 (step 75000), the fork config `pi05_pretrain_human300`
rebuilt here without importing the fork's config.py (it imports robocasa and its dataset registry at module level):
Pi0Config(pi05=True, max_token_len=200), the fork's RobocasaInputs / RobocasaOutputs (vendored unchanged in
robocasa_policy.py), upstream openpi's ModelTransformFactory (identical in the fork), mean / std normalization (the fork's DataConfig default
use_quantile_norm=False, which its create_base_config does not override, unlike upstream's) and the checkpoint's own
assets/norm_stats.json (it has no state quantiles). The fork's models/pi0.py is byte-identical to upstream's,
so adsrl_pi0.sampler's steered sampler is the fork's sampler.

Observations follow the fork's eval client (examples/robocasa/main.py): the left / right agent views and the wrist view,
each resize_with_pad to 224 and uint8; state = eef position and rotation (relative), base position and rotation, gripper
qpos; prompt = the env's task description. The 12-d actions are mapped to the env's action dict by robocasa's
convert_action; the fork executes the first REPLAN_STEPS = 5 actions of each 50-step chunk.
"""

from __future__ import annotations

import numpy as np

from adsrl_gr00t.env import LANG_KEY

CKPT = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa/ckpt/pi05_pretrain_human300/multitask_learning/75000"
REPLAN_STEPS = 5
RESIZE = 224
N_REAL = 12
STATE_KEYS = ("state.end_effector_position_relative", "state.end_effector_rotation_relative", "state.base_position",
              "state.base_rotation", "state.gripper_qpos")
ACTION_KEYS = (("action.end_effector_position", 0, 3), ("action.end_effector_rotation", 3, 6),
               ("action.gripper_close", 6, 7), ("action.base_motion", 7, 11), ("action.control_mode", 11, 12))


def load_pi05_robocasa(ckpt: str = CKPT):
    import jax.numpy as jnp
    import openpi.transforms as transforms
    from openpi.models import model as _model
    from openpi.models import pi0_config
    from openpi.shared import normalize as _normalize
    from openpi.training.config import ModelTransformFactory

    from adsrl_pi0.robocasa_policy import RobocasaInputs, RobocasaOutputs
    from adsrl_pi0.sampler import SteeredPi0

    model_config = pi0_config.Pi0Config(pi05=True, max_token_len=200)
    model = model_config.load(_model.restore_params(f"{ckpt}/params", dtype=jnp.bfloat16))
    data_transforms = transforms.Group(
        inputs=[RobocasaInputs(action_dim=model_config.action_dim, model_type=model_config.model_type)],
        outputs=[RobocasaOutputs()])
    norm_stats = _normalize.load(f"{ckpt}/assets")
    return SteeredPi0.from_parts(model, data_transforms, ModelTransformFactory()(model_config), norm_stats,
                                 use_quantiles=False)


def pi05_obs(obs):
    """adsrl_gr00t.env.policy_obs output (leading time axis 1) -> the fork client's policy input."""
    from openpi_client import image_tools

    def img(key):  # uint8 frames: upstream resize_with_pad equals the fork's (which only adds a float->uint8 cast)
        assert obs[key].dtype == np.uint8, (key, obs[key].dtype)
        return image_tools.convert_to_uint8(image_tools.resize_with_pad(np.ascontiguousarray(obs[key][0]), RESIZE,
                                                                        RESIZE))

    return {"observation/image": img("video.robot0_agentview_left"),
            "observation/wrist_image": img("video.robot0_eye_in_hand"),
            "observation/right_image": img("video.robot0_agentview_right"),
            "observation/state": np.concatenate([np.asarray(obs[k][0], np.float64) for k in STATE_KEYS]),
            "prompt": obs[LANG_KEY]}


def env_actions(actions):
    """(L, 12) env-space actions -> the env's action dict key -> (L, d) (robocasa convert_action, batched)."""
    a = np.asarray(actions)
    assert a.ndim == 2 and a.shape[1] == N_REAL, a.shape
    return {k: a[:, lo:hi] for k, lo, hi in ACTION_KEYS}


def infer(pi, obs_list, x_T, k, w):
    """(B, 50, 12) env-space actions. The output transforms run per sample: RobocasaOutputs slices actions[:, :12], which
    on a batch would cut the time axis instead of the action channels."""
    actions, state = pi.sample_normalized(obs_list, x_T, k, w)
    actions, state = np.asarray(actions), np.asarray(state)
    return np.stack([np.asarray(pi.policy._output_transform({"state": state[i], "actions": actions[i]})["actions"])
                     for i in range(len(obs_list))])


def prefix_features(model, observation):
    """Mean over the valid prefix tokens of PaliGemma's prefix output (B, 2048): the vision-language features of the
    observation, from the same prefix pass that conditions the action expert (cf. adsrl_gr00t's backbone mean)."""
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    observation = _model.preprocess_observation(None, observation, train=False)
    tokens, mask, ar_mask = model.embed_prefix(observation)
    (out, _), _ = model.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar_mask),
                                      positions=jnp.cumsum(mask, axis=1) - 1)
    m = mask[..., None].astype(jnp.float32)
    return (out.astype(jnp.float32) * m).sum(1) / m.sum(1)


class SteeredPi05RoboCasa:
    """The DSRL policy interface of adsrl_gr00t.policy.SteeredGr00t for pi0.5 on RoboCasa (train_adsrl_gr00t.py
    --policy pi05): encode(env obs list) -> (ctx, features (B, FEATURE_DIM)); sample(ctx, x_T, k, w) -> the env action
    dict, key -> (B, HORIZON, d). Features: prefix_features (2048) and the normalized, padded state (32). The
    prefix is computed twice per chunk (here and in the steered sampler): simple, and the simulator dominates."""

    NUM_STEPS, HORIZON, NOISE_DIM, N_REAL, FEATURE_DIM, EXEC_STEPS = 10, 50, 32, N_REAL, 2048 + 32, REPLAN_STEPS

    def __init__(self, ckpt: str = CKPT):
        from adsrl_pi0.sampler import module_jit_fn

        self.pi = load_pi05_robocasa(ckpt)
        assert (self.pi.num_steps, self.pi.horizon, self.pi.action_dim) == (self.NUM_STEPS, self.HORIZON,
                                                                           self.NOISE_DIM)
        self._features = module_jit_fn(prefix_features, self.pi.model)

    def encode(self, obs_list):
        ins = [pi05_obs(o) for o in obs_list]
        b = len(ins)
        bp = (1 << (b - 1).bit_length()) if b <= 4 else -(-b // 4) * 4  # SteeredPi0's batch padding
        observation, state = self.pi.prepare(ins + [ins[0]] * (bp - b))
        feat = np.asarray(self._features(observation), np.float32)[:b]
        return ins, np.concatenate([feat, np.asarray(state, np.float32)[:b]], 1)

    def sample(self, ctx, x_T, k, w):
        acts = infer(self.pi, ctx, np.asarray(x_T, np.float32), np.asarray(k), np.asarray(w, np.float32))
        return env_actions_batched(acts)


def env_actions_batched(actions):
    """(B, L, 12) -> key -> (B, L, d)."""
    a = np.asarray(actions)
    assert a.ndim == 3 and a.shape[2] == N_REAL, a.shape
    return {k: a[:, :, lo:hi] for k, lo, hi in ACTION_KEYS}
