"""Diffusion Policy (Chi et al. 2023) low-dim robomimic checkpoints as steerable base policies (env.env_type=dp_robomimic).

Base policy: the released network (ConditionalUnet1D / TransformerForDiffusion, EMA weights) in a DPPO DiffusionModel
with deterministic DDIM-K (scripts/exp15/dp_adapter.py; same cosine schedule and x0 clip as DP's DDPM-100).
Env (one per subprocess): DP's own robomimic env construction (create_env from the checkpoint's dataset metadata, its
obs_keys) + RobomimicLowdimWrapper, random resets. Each agent step:
- obs = the last n_obs_steps observations (first obs repeated after reset, as DP's MultiStepWrapper), normalized with
  the checkpoint's normalizer and flattened (To*Do);
- the steered model returns the full normalized horizon (H, A); the env executes DP's slice [To-1, To-1+n_action_steps)
  after unnormalizing (DP's predict_action), so cfg.act_steps = H (model/x_T size) and env.exec_steps = n_action_steps.
- reward: sum over executed steps of (r_t - reward_offset), r_t = robomimic sparse success (Charles's robomimic
  convention); fixed-length episodes of DP's max_steps, success does not end the episode; info["chunk_success"] = any
  r_t >= 1 in the chunk.
abs_action checkpoints: as DP's runner (controller control_delta=False; 6D rotation -> axis-angle via its
RotationTransformer, undo_transform_action copied).
Unstated choice: random (not dataset) initial states for training and eval.
"""
import os
import sys
from collections import deque

import gymnasium
import numpy as np
from gymnasium import spaces

_EXP15 = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts", "exp15")
if _EXP15 not in sys.path:
    sys.path.append(_EXP15)  # dp_adapter.py and paths.py (Diffusion Policy checkpoint/code locations)


def load_info(name):
    """Checkpoint facts the env and config need (normalizer, shapes, env-runner settings), as plain numpy."""
    import dp_adapter as D
    import torch
    from omegaconf import OmegaConf

    D._resolvers()
    p = torch.load(f"{D.ZOO}/{name}.pt", map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(p["cfg"])
    pol = cfg.policy
    rc = OmegaConf.to_container(cfg.task.env_runner, resolve=True)
    norm = {".".join(k.split(".")[2:]): v.numpy() for k, v in p["state_dict"].items()
            if k.startswith("normalizer.params_dict.") and len(k.split(".")) == 4}
    return {"name": name, "To": int(pol.n_obs_steps), "Do": int(pol.obs_dim), "A": int(pol.action_dim),
            "H": int(pol.horizon), "n_action_steps": int(rc["n_action_steps"]), "max_steps": int(rc["max_steps"]),
            "obs_keys": list(rc["obs_keys"]), "abs_action": bool(rc.get("abs_action", False)),
            "dataset_path": os.path.join(D.DATA, rc["dataset_path"].split("data/", 1)[1]), "norm": norm}


def make_dp_model(name, ddim_steps, device):
    """hydra target for cfg.model: the frozen base policy."""
    import dp_adapter as D

    return D.load(name, int(ddim_steps), device)[0]


class DPRobomimicChunkEnv(gymnasium.Env):
    def __init__(self, info, reward_offset=1.0):
        import robomimic.utils.file_utils as FileUtils
        from diffusion_policy.env.robomimic.robomimic_lowdim_wrapper import RobomimicLowdimWrapper
        from diffusion_policy.env_runner.robomimic_lowdim_runner import create_env

        meta = FileUtils.get_env_metadata_from_dataset(info["dataset_path"])
        self.rot = None
        if info["abs_action"]:
            from diffusion_policy.model.common.rotation_transformer import RotationTransformer

            meta["env_kwargs"]["controller_configs"]["control_delta"] = False
            self.rot = RotationTransformer("axis_angle", "rotation_6d")
        self.env = RobomimicLowdimWrapper(create_env(env_meta=meta, obs_keys=info["obs_keys"]), obs_keys=info["obs_keys"])
        self.To, self.na, self.A, self.H = info["To"], info["n_action_steps"], info["A"], info["H"]
        self.max_steps, self.off = info["max_steps"], float(reward_offset)
        n = info["norm"]
        self.osc, self.oof, self.asc, self.aof = n["obs.scale"], n["obs.offset"], n["action.scale"], n["action.offset"]
        d = self.To * info["Do"]
        self.observation_space = spaces.Box(-np.inf * np.ones(d, np.float32), np.inf * np.ones(d, np.float32), dtype=np.float32)
        self.action_space = spaces.Box(-np.ones(self.H * self.A, np.float32), np.ones(self.H * self.A, np.float32), dtype=np.float32)
        self.hist, self.count = deque(maxlen=self.To), 0

    def _obs(self):
        o = np.stack(self.hist, 0)
        return (o * self.osc + self.oof).reshape(-1).astype(np.float32)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.env.seed(seed)
        o = self.env.reset()
        self.hist.clear()
        for _ in range(self.To):
            self.hist.append(o)
        self.count = 0
        return self._obs(), {}

    def step(self, action):
        a = np.asarray(action, np.float32).reshape(self.H, self.A)[self.To - 1: self.To - 1 + self.na]
        a = (a - self.aof) / self.asc
        if self.rot is not None:
            a = self._undo_transform_action(a)
        total, succ = 0.0, False
        for a_t in a:
            o, r, _, _ = self.env.step(a_t)
            self.hist.append(o)
            self.count += 1
            total += float(r) - self.off
            succ |= float(r) >= 1.0
            if self.count >= self.max_steps:
                break
        obs = self._obs()
        done = self.count >= self.max_steps
        info = {"chunk_success": bool(succ)}
        if done:
            info["terminal_observation"] = obs
        return obs, total, done, False, info

    def _undo_transform_action(self, action):
        """DP RobomimicLowdimRunner.undo_transform_action (copied)."""
        raw_shape = action.shape
        if raw_shape[-1] == 20:
            action = action.reshape(-1, 2, 10)
        d_rot = action.shape[-1] - 4
        pos, rot, gripper = action[..., :3], action[..., 3:3 + d_rot], action[..., [-1]]
        uaction = np.concatenate([pos, self.rot.inverse(rot), gripper], axis=-1)
        if raw_shape[-1] == 20:
            uaction = uaction.reshape(*raw_shape[:-1], 14)
        return uaction

    def close(self):
        return


def make_dp_env_fn(info, reward_offset):
    def _f():
        return DPRobomimicChunkEnv(info, reward_offset)
    return _f


def obs_bounds(info):
    """Raw-obs bounds matching the [-1, 1] convention of AdsrlCallback.raw_obs (dumps only)."""
    n = info["norm"]
    lo, hi = (-1 - n["obs.offset"]) / n["obs.scale"], (1 - n["obs.offset"]) / n["obs.scale"]
    return {"obs_min": np.tile(lo, info["To"]), "obs_max": np.tile(hi, info["To"])}
