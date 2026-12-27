"""exp38 W1 gate: the shifted sampler time grid injects at the intended noise level, and is not a no-op.

Checks, in order (any failure exits non-zero before the probe runs):
  G1  grid       shifted_times(10, 1.0) is the uniform grid; shifted_times(10, 3.0) matches the closed form.
  G2  level      the noise level the sampler re-noises to at step k, measured from the samples themselves:
                 steering writes x_k = t_k w + (1 - t_k) a_hat, and a_hat is built from the pre-k trajectory,
                 which does not depend on w, so two draws w1, w2 from one x_T give
                     t_hat = <x_k(w1) - x_k(w2), w1 - w2> / ||w1 - w2||^2.
                 Required within 1e-3 of the grid at shift 1 AND at shift 3. No reference implementation is
                 involved and both samples share one compiled function, so this is immune to the bf16
                 recompilation noise that the first version of this gate mistook for an error (see
                 exp_38_pi05_robocasa_2026-12-21.md, 2026-12-26 12:20).
  G2b noise floor (diagnostic, not a bar) two shifts that are the same grid to 1e-7, hence the same arithmetic
                 in two compilations: the size of the difference the old bar was reading.
  G3  knob       shift = 3 changes the sampled chunk (mean |d| > 1e-3): the grid actually reaches the model.
  G4  finite     every sampled chunk is finite at shift 3, unsteered and steered.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from adsrl_gr00t.env import RoboCasaVecEnv  # noqa: E402
from adsrl_gr00t.policy import lowfreq_noise  # noqa: E402
from adsrl_pi0.sampler import shifted_times  # noqa: E402

K = 10
KS = (2, 4, 6, 8)


def main():
    task = sys.argv[1] if len(sys.argv) > 1 else "PickPlaceToasterToCounter"
    ok = True

    t1, t3 = shifted_times(K, 1.0), shifted_times(K, 3.0)
    ref1 = np.array([1 - j / K for j in range(K + 1)], np.float32)
    ref3 = np.array([3 * (1 - j / K) / (1 + 2 * (1 - j / K)) for j in range(K + 1)], np.float32)
    print("G1 times s=1", np.round(t1, 4), "\nG1 times s=3", np.round(t3, 4), flush=True)
    for name, got, ref in (("s=1", t1, ref1), ("s=3", t3, ref3)):
        d = float(np.abs(got - ref).max())
        print(f"G1 {name}: max |d| vs closed form = {d:.2e}", "PASS" if d < 1e-6 else "FAIL", flush=True)
        ok &= d < 1e-6

    from adsrl_pi0.robocasa import SteeredPi05RoboCasa

    pol = SteeredPi05RoboCasa()
    venv = RoboCasaVecEnv(1, task)
    obs = venv.reset([0], [20_000])[0]
    ctx, _ = pol.encode([obs])
    H, D, n_real = pol.HORIZON, pol.NOISE_DIM, pol.N_REAL
    rng = np.random.default_rng(0)
    M = 4
    x_T = rng.standard_normal((M, H, D)).astype(np.float32)
    w1 = lowfreq_noise(x_T, rng.standard_normal((M, 3 * n_real)).astype(np.float32), 3)
    w2 = lowfreq_noise(x_T, rng.standard_normal((M, 3 * n_real)).astype(np.float32), 3)

    def sample(shift, k, w):
        pol.pi.shift = shift
        out = np.asarray(pol.pi.sample_normalized(ctx * M, x_T, k, w)[0], np.float64)
        pol.pi.shift = 1.0
        return out

    # G2: the injected noise level, read off the samples. The measurement needs the state AT step k, so it is
    # run with the trajectory-returning sampler.
    import jax

    from adsrl_pi0.sampler import module_jit_fn, steered_sample_actions

    traj_fn = module_jit_fn(steered_sample_actions, pol.pi.model,
                            static_argnames=("num_steps", "shift", "return_trajectory"))
    observation, _ = pol.pi.prepare(ctx * M)

    def state_at(shift, k, w):
        _, traj = traj_fn(observation, x_T, np.full(M, k, np.int32), w, num_steps=K, shift=shift,
                          return_trajectory=True)
        return np.asarray(jax.device_get(traj)[k], np.float64)

    dw = (w1 - w2).reshape(M, -1)
    for shift, grid in ((1.0, t1), (3.0, t3)):
        for k in KS:
            dx = (state_at(shift, k, w1) - state_at(shift, k, w2)).reshape(M, -1)
            t_hat = float(np.mean((dx * dw).sum(1) / (dw * dw).sum(1)))
            d = abs(t_hat - float(grid[k]))
            print(f"G2 shift {shift} k={k}: t_hat = {t_hat:.6f}, grid = {grid[k]:.6f}, |d| = {d:.2e}",
                  "PASS" if d < 1e-3 else "FAIL", flush=True)
            ok &= d < 1e-3

    a_uniform = sample(1.0, 4, w1)
    a_g1 = sample(1.0 + 1e-7, 4, w1)
    a_g2 = sample(1.0 + 2e-7, 4, w1)
    print("G2b compilation noise floor: grid(1+1e-7) vs grid(1+2e-7) max |d| = %.3e; uniform vs grid(1+1e-7) "
          "max |d| = %.3e (diagnostic)" % (np.abs(a_g1 - a_g2).max(), np.abs(a_uniform - a_g1).max()), flush=True)

    a_s3 = sample(3.0, 4, w1)
    m = float(np.abs(a_uniform - a_s3).mean())
    print(f"G3 shift 3 vs shift 1 (k=4): mean |d| = {m:.3e}", "PASS" if m > 1e-3 else "FAIL", flush=True)
    ok &= m > 1e-3

    a_base3 = sample(3.0, K, w1)  # k = K: no injection, the unsteered chunk under the shifted grid
    fin = bool(np.isfinite(a_s3).all() and np.isfinite(a_base3).all())
    print(f"G4 finite at shift 3 (steered and unsteered): {fin}", "PASS" if fin else "FAIL", flush=True)
    print("G4 |a| mean: uniform %.4f, shift3 steered %.4f, shift3 unsteered %.4f"
          % (np.abs(a_uniform).mean(), np.abs(a_s3).mean(), np.abs(a_base3).mean()), flush=True)
    ok &= fin

    print("GATE", "PASS" if ok else "FAIL", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
