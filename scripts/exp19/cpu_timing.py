"""exp19: is CPU enough for pi0.5 test-time guidance? Times one sampler call (guided + unguided chunk) for base, one
guided step (k9) and every step (all) at batch 1, on whatever JAX backend is active.
  --save <obs.pkl>: (GPU node, needs rendering) save one first-chunk observation of libero_object_temp_x0.3 task 0;
  --load <obs.pkl>: time the sampler on it (run with JAX_PLATFORMS=cpu on a CPU node).
    python scripts/exp19/cpu_timing.py --save obs.pkl ; JAX_PLATFORMS=cpu python scripts/exp19/cpu_timing.py --load obs.pkl"""

import argparse
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save")
    p.add_argument("--load")
    p.add_argument("--reps", type=int, default=3)
    a = p.parse_args()
    if a.save:
        from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv

        venv = MultiTaskLiberoVecEnv(1, [0], suite="libero_object_temp_x0.3", seed=0, with_objects=True)
        o = venv.reset([0], [0])[0]
        pickle.dump(dict(pi0=o["pi0"], eef=o["state"][:3], target=o["objects"][o["interest"][0]]), open(a.save, "wb"))
        venv.close()
        return
    import jax

    from adsrl_pi0.sampler import SteeredPi0
    from pi05_guidance import Guided, parse_condition

    print("backend", jax.default_backend(), "devices", jax.devices(), flush=True)
    d = pickle.load(open(a.load, "rb"))
    t0 = time.time()
    pi0 = SteeredPi0.load_model("pi05")
    g = Guided(pi0, 1)
    print(f"load {time.time() - t0:.0f}s", flush=True)
    x_T = np.random.default_rng(0).standard_normal((1, pi0.horizon, pi0.action_dim)).astype(np.float32)
    args = (np.asarray(d["eef"], np.float32)[None], np.asarray(d["target"], np.float32)[None], np.ones(1, np.float32))
    for cond in ("base", "k9:100", "all:100"):
        t0 = time.time()
        g([d["pi0"]], x_T, *parse_condition(cond, pi0.num_steps), 1.0, *args)
        first = time.time() - t0
        ts = []
        for _ in range(a.reps):
            t0 = time.time()
            g([d["pi0"]], x_T, *parse_condition(cond, pi0.num_steps), 1.0, *args)
            ts.append(time.time() - t0)
        print(f"[{cond}] first call (compile) {first:.1f}s, then median {np.median(ts):.2f}s per call (batch 1)",
              flush=True)


if __name__ == "__main__":
    main()
