"""exp38 diagnostic: how much DSRL's action z can move pi0.5's executed chunk at flow step k on a RoboCasa task.

Control authority O(k) = vz(k) / vz(0). vz(k) is the variance of the executed chunk across R draws of the agent's action
z ~ N(0, I), with the base noise x_T held fixed. The chunk is the first REPLAN_STEPS steps x 12 real dims, in normalized
model space. z is injected exactly as in training: adsrl_gr00t.policy.lowfreq_noise(x_T, z, n_modes) at step k.

States: S reset seeds of the task (seed 20_000 + s, disjoint from the training and eval seeds 0..). Per seed, one
unsteered rollout (k = NUM_STEPS, seeded noise) is probed at chunks --chunks (0 = the initial state). Per state: M base
noises x R draws of z, for every k in 0..NUM_STEPS-1.

--num_steps K: probe with the same checkpoint sampled with K flow steps (default 10, the policy's own); the rollouts
that produce the states always use the policy's 10 steps, so every K sees the same states (factor: noise schedule).
--no_prompt: probe with an empty language prompt (factor: conditioning; a diagnostic, not a steering objective).

--w full: w ~ N(0, I) over the whole (H, 32) noise instead (exp15 pi05_windows' steering noise), so O(k) is comparable
with the LIBERO windows of exp15/16/36 (there: open fraction over B x C = 8 x 16 samples).

Rows: seed, chunk, k, m, vz (variance summed over the executed chunk's dims, unbiased over R), vz_all (the same over the
whole H x 12 chunk). summarize() prints the mean of
vz(k) / vz(0) per (seed, chunk) state, pooled over states, with a bootstrap 95% interval over states.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from adsrl_gr00t.env import RoboCasaVecEnv  # noqa: E402
from adsrl_gr00t.policy import lowfreq_noise  # noqa: E402


def chunk_variance(out, M, R, steps, n_real):
    """out (M * R, H, D) normalized actions, R draws per base noise -> (M,) summed variance of the first steps."""
    f = np.asarray(out, np.float64)[:, :steps, :n_real].reshape(M, R, -1)
    return ((f - f.mean(1, keepdims=True)) ** 2).sum(-1).sum(1) / (R - 1)


def summarize(path, col="vz"):
    rows = list(csv.DictReader(open(path)))
    if col not in rows[0]:
        return
    v = {}
    for r in rows:
        v.setdefault((r["seed"], r["chunk"]), {}).setdefault(int(r["k"]), []).append(float(r[col]))
    ks = sorted({int(r["k"]) for r in rows})
    ratios = np.array([[np.mean(d[k]) / np.mean(d[0]) for k in ks] for d in v.values() if set(ks) <= set(d)])
    boot = np.random.default_rng(0).integers(0, len(ratios), (2000, len(ratios)))
    lo, hi = np.percentile(ratios[boot].mean(1), [2.5, 97.5], axis=0)
    print(f"{col}: {len(ratios)} states")
    for j, k in enumerate(ks):
        print(f"k{k}: O = {ratios[:, j].mean():.3f} [{lo[j]:.3f}, {hi[j]:.3f}]")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="CoffeeSetupMug")
    p.add_argument("--out", required=True)
    p.add_argument("--n_seeds", type=int, default=10)
    p.add_argument("--chunks", type=int, nargs="+", default=[0, 15, 30])
    p.add_argument("--n_noise", type=int, default=8)
    p.add_argument("--n_z", type=int, default=8)
    p.add_argument("--n_modes", type=int, default=3)
    p.add_argument("--w", choices=["lowfreq", "full"], default="lowfreq")
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--shift", type=float, default=1.0,
                   help="sampler time-grid shift (factor: noise SCHEDULE SHAPE, W1). 1.0 = the policy's uniform "
                        "Euler grid t = 1 - k/K; 3.0 spends more steps at high noise (SD3.5's default shift). "
                        "Only the probe's sampler is shifted; the rollouts that make the states always use the "
                        "policy's own uniform 10 steps, so every setting sees the same states.")
    p.add_argument("--no_prompt", action="store_true")
    p.add_argument("--probe_batch", type=int, default=0,
                   help="samples per policy call in the probe (0 = all n_noise * n_z at once); smaller fits next to training runs")
    p.add_argument("--k0_samples", type=int, default=0,
                   help="instead of the k-sweep: save this many fresh unsteered chunks per state (x_T ~ N(0, I) each; "
                        "normalized model space, (N, H, n_real)) as <out>/k0_<seed>_<chunk>.npy, for the Gaussian null")
    p.add_argument("--save_raw", action="store_true",
                   help="also save the executed chunks of the k-sweep per state as <out>/raw_<seed>_<chunk>.npy "
                        "(K, n_noise * n_z, EXEC_STEPS, n_real), base noise m = row // n_z, for mode analyses")
    p.add_argument("--summarize", action="store_true")
    a = p.parse_args()
    path = os.path.join(a.out, "authority.csv")
    if a.summarize:
        summarize(path)
        summarize(path, "vz_all")
        return

    from adsrl_pi0.robocasa import SteeredPi05RoboCasa

    pol = SteeredPi05RoboCasa()
    H, D, n_real, E = pol.HORIZON, pol.NOISE_DIM, pol.N_REAL, pol.EXEC_STEPS
    K, K_roll = a.num_steps, pol.NUM_STEPS
    venv = RoboCasaVecEnv(1, a.task)
    os.makedirs(a.out, exist_ok=True)
    done = set()
    if os.path.exists(path):
        done = {(int(r["seed"]), int(r["chunk"])) for r in csv.DictReader(open(path)) if int(r["k"]) == K - 1}
    fh = open(path, "a", newline="")
    w = csv.DictWriter(fh, ["seed", "chunk", "k", "m", "vz", "vz_all"])
    if not done and fh.tell() == 0:
        w.writeheader()
    M, R = a.n_noise, a.n_z
    for s in range(a.n_seeds):
        seed = 20_000 + s
        obs = venv.reset([0], [seed])[0]
        steps, chunk, t0 = 0, 0, time.time()
        while chunk <= max(a.chunks):
            ctx, _ = pol.encode([obs])
            k0_path = os.path.join(a.out, f"k0_{seed}_{chunk}.npy")
            if a.k0_samples and chunk in a.chunks and not os.path.exists(k0_path):
                x = np.random.default_rng([seed, chunk, 2]).standard_normal((a.k0_samples, H, D)).astype(np.float32)
                B = a.probe_batch or a.k0_samples
                out = np.concatenate([np.asarray(pol.pi.sample_normalized(ctx * len(x[i:i + B]), x[i:i + B], 0,
                                                                          x[i:i + B])[0])
                                      for i in range(0, a.k0_samples, B)])
                np.save(k0_path + ".tmp.npy", out[..., :n_real].astype(np.float32))
                os.replace(k0_path + ".tmp.npy", k0_path)
                print(f"seed {seed} chunk {chunk} (step {steps}): k0 samples saved, {time.time() - t0:.0f}s", flush=True)
            if not a.k0_samples and chunk in a.chunks and (seed, chunk) not in done:
                rng = np.random.default_rng([seed, chunk])
                x_T = np.repeat(rng.standard_normal((M, H, D)).astype(np.float32), R, 0)
                probe_ctx = [dict(c, prompt="") for c in ctx] if a.no_prompt else ctx
                pol.pi.num_steps, pol.pi.shift = K, a.shift
                raw = []
                for k in range(K):
                    if a.w == "full":
                        wk = rng.standard_normal((M * R, H, D)).astype(np.float32)
                    else:
                        z = rng.standard_normal((M * R, a.n_modes * n_real)).astype(np.float32)
                        wk = lowfreq_noise(x_T, z, a.n_modes)
                    B = a.probe_batch or M * R
                    out = np.concatenate([np.asarray(pol.pi.sample_normalized(probe_ctx * len(x_T[i:i + B]), x_T[i:i + B], k, wk[i:i + B])[0])
                                          for i in range(0, M * R, B)])
                    if a.save_raw:
                        raw.append(np.asarray(out, np.float32)[:, :E, :n_real])
                    for m, (v, va) in enumerate(zip(chunk_variance(out, M, R, E, n_real),
                                                    chunk_variance(out, M, R, H, n_real))):
                        w.writerow(dict(seed=seed, chunk=chunk, k=k, m=m, vz=float(v), vz_all=float(va)))
                pol.pi.num_steps, pol.pi.shift = K_roll, 1.0
                if a.save_raw:
                    raw_path = os.path.join(a.out, f"raw_{seed}_{chunk}.npy")
                    np.save(raw_path + ".tmp.npy", np.stack(raw))
                    os.replace(raw_path + ".tmp.npy", raw_path)
                fh.flush()
                print(f"seed {seed} chunk {chunk} (step {steps}): {time.time() - t0:.0f}s", flush=True)
            x0 = np.random.default_rng([seed, chunk, 1]).standard_normal((1, H, D)).astype(np.float32)
            acts = pol.sample(ctx, x0, K_roll, x0)
            (obs, n, succ), = venv.step_chunk([0], [{key: v[0, :E] for key, v in acts.items()}])
            steps, chunk = steps + n, chunk + 1
            if succ or steps >= venv.max_steps:
                break
    fh.close()
    venv.close()
    if a.k0_samples:
        return
    summarize(path)
    summarize(path, "vz_all")


if __name__ == "__main__":
    main()
