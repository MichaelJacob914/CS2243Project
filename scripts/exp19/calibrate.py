"""exp19 strength calibration: executed-action change (disp, env units) of guidance at lambda_ref for every step
setting, on the first chunk of episodes of the sweep tasks, and the lambda that would give each target disp under a
linear scaling (lambda_target = lambda_ref * target / disp). Writes calibration.json in --out.
    python scripts/exp19/calibrate.py --out <dir>"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pi05_guidance import QUERY_FREQ, Guided, parse_condition  # noqa: E402

from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv  # noqa: E402
from adsrl_pi0.sampler import SteeredPi0  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_object_temp_x0.3")
    p.add_argument("--tasks", type=int, nargs="+", default=[0, 1, 2, 5, 6, 9])
    p.add_argument("--lam_ref", type=float, default=1024.0)
    p.add_argument("--targets", type=float, nargs="+", default=[0.03, 0.1, 0.3])
    p.add_argument("--n_init", type=int, default=2, help="init states per task")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pi0 = SteeredPi0.load_model("pi05")
    g = Guided(pi0, 1)
    venv = MultiTaskLiberoVecEnv(len(a.tasks) * a.n_init, a.tasks, suite=a.suite, seed=0, with_objects=True)
    ids = list(range(venv.n))
    obs = venv.reset(ids, [int(venv.offsets[j] + i) for j in range(len(a.tasks)) for i in range(a.n_init)])
    H, A = pi0.horizon, pi0.action_dim
    x_T = np.random.default_rng(0).standard_normal((venv.n, H, A)).astype(np.float32)
    eef = np.stack([o["state"][:3] for o in obs]).astype(np.float32)
    target = np.stack([o["objects"][o["interest"][0]] for o in obs]).astype(np.float32)
    active = np.ones(venv.n, np.float32)
    res = {}
    for steps in [f"k{k}" for k in range(pi0.num_steps)] + ["all"]:
        a_g, a_u, e_g, e_u, applied = g([o["pi0"] for o in obs], x_T, *parse_condition(f"{steps}:{a.lam_ref}",
                                        pi0.num_steps), 1.0, eef, target, active)
        disp = float(np.linalg.norm(a_g[:, :QUERY_FREQ] - a_u[:, :QUERY_FREQ], axis=-1).mean())
        res[steps] = dict(disp=disp, energy_ratio=float(np.mean(e_g / e_u)), applied=float(applied.mean()),
                          lam={str(t): a.lam_ref * t / disp for t in a.targets})
        print(f"{steps:4s} disp {disp:.4f} E/E0 {res[steps]['energy_ratio']:.3f} applied {applied.mean():.3f} "
              f"lambda for targets {[round(v) for v in res[steps]['lam'].values()]}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(args=vars(a), steps=res), open(os.path.join(a.out, "calibration.json"), "w"), indent=1)
    venv.close()


if __name__ == "__main__":
    main()
