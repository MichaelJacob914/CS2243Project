"""exp19 pre-deployment estimate of the best guidance step (no rollouts). For every step setting (k0..k9, all), bisect
lambda (log scale) until the first-chunk executed-action change (disp, env units) on a few start states equals
--target, then record the guided / unguided energy ratio there. Efficiency = (1 - E/E0) / disp: how much of the
action change goes toward lowering the energy. The prediction is the ranking of steps by efficiency; it is compared
with rollout success at matched action change (scripts/exp19/summarize.py) separately.
    python scripts/exp19/estimate.py --out <dir>"""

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
    p.add_argument("--n_init", type=int, default=4, help="start states per task (init states 0..n_init-1)")
    p.add_argument("--targets", type=float, nargs="+", default=[0.05, 0.15, 0.3])
    p.add_argument("--iters", type=int, default=12)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    pi0 = SteeredPi0.load_model("pi05")
    g = Guided(pi0, 1)
    venv = MultiTaskLiberoVecEnv(len(a.tasks) * a.n_init, a.tasks, suite=a.suite, seed=0, with_objects=True)
    obs = venv.reset(list(range(venv.n)),
                     [int(venv.offsets[j] + i) for j in range(len(a.tasks)) for i in range(a.n_init)])
    x_T = np.random.default_rng(0).standard_normal((venv.n, pi0.horizon, pi0.action_dim)).astype(np.float32)
    eef = np.stack([o["state"][:3] for o in obs]).astype(np.float32)
    target = np.stack([o["objects"][o["interest"][0]] for o in obs]).astype(np.float32)
    active = np.ones(venv.n, np.float32)
    pis = [o["pi0"] for o in obs]

    def probe(steps, lam):
        a_g, a_u, e_g, e_u, _ = g(pis, x_T, *parse_condition(f"{steps}:{lam}", pi0.num_steps), 1.0, eef, target, active)
        disp = float(np.linalg.norm(a_g[:, :QUERY_FREQ] - a_u[:, :QUERY_FREQ], axis=-1).mean())
        return disp, float(np.mean(e_g) / np.mean(e_u))

    res = {}
    for steps in [f"k{k}" for k in range(pi0.num_steps)] + ["all"]:
        res[steps] = {}
        for t in a.targets:
            lo, hi = 0.0, 7.0  # log10 lambda
            for _ in range(a.iters):
                mid = (lo + hi) / 2
                disp, ratio = probe(steps, 10 ** mid)
                lo, hi = (mid, hi) if disp < t else (lo, mid)
            res[steps][str(t)] = dict(lam=10 ** mid, disp=disp, energy_ratio=ratio, efficiency=(1 - ratio) / disp)
            print(f"{steps:4s} target {t:.2f}: lambda {10 ** mid:9.0f} disp {disp:.3f} E/E0 {ratio:.3f} "
                  f"efficiency {(1 - ratio) / disp:.3f}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(args=vars(a), steps=res), open(os.path.join(a.out, "estimate.json"), "w"), indent=1)
    venv.close()


if __name__ == "__main__":
    main()
