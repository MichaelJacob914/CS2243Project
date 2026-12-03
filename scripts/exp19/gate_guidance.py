"""exp19 gate for adsrl_pi0/guidance.py on LIBERO-PRO object x0.3 task 0 (2 envs):
  1. parity: lambda = 0 gives the unguided chunk, and both equal SteeredPi0.infer(k=0, w=x_T) (the existing sampler);
  2. energy: guided energy falls with lambda at one step and at every step, full Jacobian and identity;
  3. kinematics: the integrated end-effector waypoint (p_eef + 0.05 cumsum a[:3]) vs the realized end-effector position
     after each executed chunk of the base policy (error and direction cosine).
    python scripts/exp19/gate_guidance.py"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pi05_guidance import QUERY_FREQ, Guided, parse_condition  # noqa: E402

from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv  # noqa: E402
from adsrl_pi0.guidance import OSC_POS_SCALE  # noqa: E402
from adsrl_pi0.sampler import SteeredPi0  # noqa: E402


def main():
    pi0 = SteeredPi0.load_model("pi05")
    venv = MultiTaskLiberoVecEnv(2, [0], suite="libero_object_temp_x0.3", seed=0, with_objects=True)
    obs = venv.reset([0, 1], [0, 1])
    obj = obs[0]["interest"][0]
    print("objects of interest", obs[0]["interest"], "target", obs[0]["objects"][obj], "eef", obs[0]["state"][:3])
    H, A = pi0.horizon, pi0.action_dim
    x_T = np.random.default_rng(0).standard_normal((2, H, A)).astype(np.float32)
    eef = np.stack([o["state"][:3] for o in obs]).astype(np.float32)
    target = np.stack([o["objects"][obj] for o in obs]).astype(np.float32)
    active = np.ones(2, np.float32)
    pis = [o["pi0"] for o in obs]

    for full in (1, 0):
        g = Guided(pi0, full)
        a_g, a_u, e_g, e_u, applied = g(pis, x_T, *parse_condition("base", pi0.num_steps), 1.0, eef, target, active)
        ref = pi0.infer(pis, x_T, np.zeros(2, np.int32), x_T)
        print(f"[parity full_jacobian={full}] |guided-unguided| {np.abs(a_g - a_u).max():.2e}  "
              f"|unguided-SteeredPi0| {np.abs(a_u - ref).max():.2e}  applied {applied}")
        for cond in ("k0:4", "k5:1", "k5:4", "k5:16", "k9:16", "all:1", "all:4"):
            a_g, a_u, e_g, e_u, applied = g(pis, x_T, *parse_condition(cond, pi0.num_steps), 1.0, eef, target, active)
            d = np.linalg.norm(a_g[:, :QUERY_FREQ] - a_u[:, :QUERY_FREQ], axis=-1).mean()
            print(f"[energy full={full}] {cond:6s} energy {e_g.round(4)} vs unguided {e_u.round(4)} "
                  f"disp {d:.4f} applied {applied.round(3)}")

    g = Guided(pi0, 1)
    err, cos = [], []
    for _ in range(6):
        eef = np.stack([o["state"][:3] for o in obs]).astype(np.float32)
        _, a_u, *_ = g([o["pi0"] for o in obs], x_T, *parse_condition("base", pi0.num_steps), 1.0, eef, target, active)
        pred = eef + OSC_POS_SCALE * np.clip(a_u[:, :QUERY_FREQ, :3], -1, 1).sum(1)
        res = venv.step_chunk([0, 1], [a_u[j, :QUERY_FREQ] for j in range(2)])
        obs = [r[0] for r in res]
        real = np.stack([o["state"][:3] for o in obs])
        err.append(np.linalg.norm(pred - real, axis=-1))
        dp, dr = pred - eef, real - eef
        cos.append((dp * dr).sum(-1) / (np.linalg.norm(dp, axis=-1) * np.linalg.norm(dr, axis=-1) + 1e-9))
        print(f"[kinematics] predicted move {np.linalg.norm(dp, axis=-1).round(4)} realized "
              f"{np.linalg.norm(dr, axis=-1).round(4)} error {err[-1].round(4)} cos {cos[-1].round(3)}")
        x_T = np.random.default_rng(len(err)).standard_normal((2, H, A)).astype(np.float32)
    print(f"[kinematics] mean error {np.mean(err):.4f} m, mean cos {np.mean(cos):.3f} (nominal OSC scale; "
          f"guidance.POS_SCALE calibrates the magnitude)")
    venv.close()


if __name__ == "__main__":
    main()
