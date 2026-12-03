"""pi0.5 (openpi pi05_libero) as a LIBERO-Pro2.0 AgentAdapter (exp17), for scored runs through the benchmark's own
scheduler: python service-source/scripts/run_policy.py --adapter-factory pi05_pro2_adapter:create_adapter ...

Plain pi0.5, no steering: the same sampler the DSRL runs use (adsrl_pi0.sampler.SteeredPi0, k = 0 with w = x_T is
openpi's sample_actions), the same preprocessing (adsrl_pi0.env.process_obs: the server sends raw robosuite images
and the eef quaternion in xyzw order, which process_obs flips/converts exactly as for our LIBERO runs). One chunk
of 10 actions per query; the first `query_freq` are executed before the next query (10 = our DSRL recipe; openpi's
own LIBERO eval uses 5). Noise is seeded from the episode seed, so an episode is reproducible.
"""

import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

NOISE_DIM = 32


class Pi05Adapter:
    AGENT_NAME = "pi05-openpi"
    AGENT_VERSION = "0.1.0"

    def __init__(self, query_freq: int = 10, model: str = "pi05"):
        from adsrl_pi0.sampler import SteeredPi0

        self.pi0 = SteeredPi0.load_model(model)
        self.query_freq = int(query_freq)
        self.queue, self.rng, self.prompt = [], np.random.default_rng(0), ""

    def describe(self):
        from libero_remote.runner.agent import AgentCapabilities

        return AgentCapabilities(agent_name=self.AGENT_NAME, agent_version=self.AGENT_VERSION,
                                 required_cameras=("agentview", "robot0_eye_in_hand"),
                                 required_observation_fields=("robot0_eef_pos", "robot0_eef_quat_xyzw",
                                                              "robot0_gripper_qpos"),
                                 control_mode="relative", maximum_inference_seconds=120.0)

    def reset(self, episode) -> None:
        self.prompt = str(episode.instruction)
        self.rng = np.random.default_rng(int(episode.seed))
        self.queue = []

    def act(self, observation) -> np.ndarray:
        from adsrl_pi0.env import process_obs

        if not self.queue:
            raw = {"agentview_image": observation["agentview_image"],
                   "robot0_eye_in_hand_image": observation["robot0_eye_in_hand_image"],
                   "robot0_eef_pos": observation["robot0_eef_pos"],
                   "robot0_eef_quat": observation["robot0_eef_quat_xyzw"],
                   "robot0_gripper_qpos": observation["robot0_gripper_qpos"]}
            prompt = str(observation.get("instruction", self.prompt))
            pi_in = process_obs(raw, prompt, 64)["pi0"]
            x = self.rng.standard_normal((1, self.pi0.horizon, NOISE_DIM)).astype(np.float32)
            chunk = np.asarray(self.pi0.infer([pi_in], x, np.zeros(1, np.int32), x)[0])
            self.queue = list(chunk[: self.query_freq])
        a = np.asarray(self.queue.pop(0), np.float32)[:7]
        if a.shape != (7,) or not np.isfinite(a).all():
            raise ValueError(f"bad pi0.5 action {a}")
        return np.clip(a, -1.0, 1.0)

    def close(self) -> None:
        self.queue = []


def create_adapter(**kwargs):
    return Pi05Adapter(**kwargs)
