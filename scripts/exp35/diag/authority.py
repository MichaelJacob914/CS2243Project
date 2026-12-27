"""exp35 diagnostic: how much of GR00T's action chunk the noise still controls at flow step k (k = 0..3).

For S states per task (initial states of seeds 0..S-1, and the states after 2 and 4 base-policy chunks), M base noises
x_T and, per x_T, R re-draws of the noise injected at step k, in two variants:
  full  w ~ iid N(0, I) on the whole (16, 32) noise (the re-noising of policy.SteeredGr00t.sample);
  dsrl  w = lowfreq_noise(x_T, z, 3), z ~ N(0, I): only the 3 x 12 low-frequency coefficients the DSRL agent sets.
Within-x_T variance over the R draws, averaged over the 16 steps, per real action channel (unnormalized units), plus the
channel's pooled std over the k = 0 full samples of the same state. The summary standardizes each channel by that std
and keeps only channels that move (std > 1e-2 x the state's largest channel std; constant channels such as an unused
base would otherwise divide by ~0), sums them, and reports per task and k the mean and its ratio to k = 0
(rho_noise(k) = 1 - ratio). Writes one JSON line per (task, state, k, variant).

Usage (GPU): python scripts/exp35/diag/authority.py --tasks OpenDrawer CoffeeSetupMug --out <file.jsonl>
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
from adsrl_gr00t.env import RoboCasaVecEnv  # noqa: E402
from adsrl_gr00t.policy import HORIZON, NOISE_DIM, NUM_STEPS, SteeredGr00t, lowfreq_noise  # noqa: E402

N_MODES = 3


def repeat_ctx(ctx, j, n):
    return {key: v[j:j + 1].repeat_interleave(n, 0) for key, v in ctx.items()}


def flat(acts):
    """Unnormalized action dict -> (B, 16, 12) float64, keys in sorted order."""
    return np.concatenate([np.asarray(acts[k], np.float64) for k in sorted(acts)], -1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--states", type=int, default=8, help="initial states (seeds) per task")
    p.add_argument("--chunks_at", type=int, nargs="+", default=[0, 2, 4], help="collect after this many base chunks")
    p.add_argument("--M", type=int, default=8, help="base noises x_T per state")
    p.add_argument("--R", type=int, default=16, help="re-draws of the step-k noise per x_T")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    pol = SteeredGr00t(a.model_path)
    rng = np.random.default_rng(a.seed)
    out = open(a.out, "a")
    n = a.M * a.R
    for task in a.tasks:
        t0 = time.time()
        venv = RoboCasaVecEnv(a.states, task)
        ids = list(range(a.states))
        obs = venv.reset(ids, list(range(a.states)))
        done = [False] * a.states
        for c in range(max(a.chunks_at) + 1):
            live = [i for i in ids if not done[i]]
            ctx, _ = pol.encode([obs[i] for i in live])
            if c in a.chunks_at:
                for j, i in enumerate(live):
                    cj = repeat_ctx(ctx, j, n)
                    x_T = np.repeat(rng.standard_normal((a.M, HORIZON, NOISE_DIM)).astype(np.float32), a.R, 0)
                    res = {}
                    for k in range(NUM_STEPS):
                        kk = np.full(n, k)
                        w_full = rng.standard_normal((n, HORIZON, NOISE_DIM)).astype(np.float32)
                        z = rng.standard_normal((n, N_MODES * 12)).astype(np.float32)
                        res[(k, "full")] = flat(pol.sample(cj, x_T, kk, w_full))
                        res[(k, "dsrl")] = flat(pol.sample(cj, x_T, kk, lowfreq_noise(x_T, z, N_MODES)))
                    scale = res[(0, "full")].reshape(-1, res[(0, "full")].shape[-1]).std(0)
                    for (k, var), acts in res.items():
                        within = acts.reshape(a.M, a.R, HORIZON, -1).var(1).mean((0, 1))  # (12,)
                        out.write(json.dumps(dict(task=task, seed=i, chunk=c, k=k, variant=var,
                                                  within=within.tolist(), scale=scale.tolist())) + "\n")
                    out.flush()
            if c == max(a.chunks_at):
                break
            # advance every live env by one base-policy chunk (k = 0, Gaussian noise)
            x0 = rng.standard_normal((len(live), HORIZON, NOISE_DIM)).astype(np.float32)
            acts = pol.sample(ctx, x0, np.zeros(len(live), int), x0)
            results = venv.step_chunk(live, [{key: v[j] for key, v in acts.items()} for j in range(len(live))])
            for i, (o, _, succ) in zip(live, results):
                obs[i] = o
                done[i] = done[i] or bool(succ)
        venv.close()
        print(f"{task} done in {time.time() - t0:.0f}s", flush=True)
    out.close()

    summarize(a.out, a.tasks)


def standardized(r):
    """Sum over moving channels of within-variance / scale^2."""
    w, s = np.asarray(r["within"]), np.asarray(r["scale"])
    keep = s > 1e-2 * s.max()
    return float((w[keep] / s[keep] ** 2).sum()), int(keep.sum())


def summarize(path, tasks):
    rows = [json.loads(line) for line in open(path)]
    for task in tasks:
        for var in ("full", "dsrl"):
            vals = []
            for k in range(NUM_STEPS):
                rs = [r for r in rows if r["task"] == task and r["variant"] == var and r["k"] == k]
                vals.append(np.mean([standardized(r)[0] for r in rs]))
            nch = np.mean([standardized(r)[1] for r in rows if r["task"] == task])
            print(task, var, f"channels {nch:.1f}", " ".join(f"k{k} {v:.2f} ({v / vals[0]:.2f})"
                                                           for k, v in enumerate(vals)), flush=True)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
