"""Critical windows of pi0.5 (openpi pi05_libero, flow matching, 10 Euler steps) on LIBERO tasks.

Same measurement as measure_windows.py's steering form, with Charles's pi0.5 steering sampler
(adsrl_pi0/sampler.py: at step k the clean estimate is re-noised with w at noise level t_k; k=0 replaces x_T):
- States: on-policy states of the unsteered pi0.5 (full Gaussian noise per chunk, query_freq 5 as openpi's LIBERO
  eval), every chunk of --episodes episodes from the task's init states; --states_per_task sampled uniformly.
- Per state: B base noises x_T (full (H, 32) Gaussian), C steering noises w per base; for each k = 0..9 the
  steered chunk a(x_T_b, k, w_bc). Open fraction O(k) = mean_b sum_d Var_c(f) / total Var(f), total over the B*C
  fresh samples at k = 0 (exp14 windows.open_fraction). Window midpoint = where 1 - O crosses 0.5 (exp14 curve_stats).
- Features (normalized model space, 7 real action dims): "action" (whole H x 7 chunk), "exec" (the first
  query_freq executed steps), "grip" (gripper dim over the executed steps).
Outputs: <out>/<suite>_<task>/state_XXXX.pkl (O curves), meta.json, states kept as rendered prompts only.
Run with the pi0.5 venv (.venv-pi05):
    python scripts/exp15/pi05_windows.py --suite libero_90 --tasks 14 28 77 --out <dir>
    python scripts/exp15/pi05_windows.py --suite libero_90 --tasks 14 28 77 --out <dir> --authority_only
--authority_only: same state collection (same seeds), then B*C fresh unsteered samples per state (k=0), saved for the
spread (lambda_1) and the exact Gaussian-null window (summarize.py); state pool re-collected, so states match the window
run only if the LIBERO rollouts are bit-reproducible (chunk_index recorded to check).
--model pi0: the same measurement on pi0 (pi0_libero, horizon 50); executed part and rollouts also use 5 steps
(openpi's LIBERO example), not exp7's query_freq 20.
Unstated choices: full (not tiled) noise, as Charles's pi0.5 base evals; B=8, C=16; executed part = first 5 steps.
"""
import argparse
import json
import os
import pickle
import time

import numpy as np

from paths import PI05_ROOT  # noqa: E402  (sys.path: repo, exp14)
import windows as W  # noqa: E402  exp14 open_fraction / curve_stats (numpy only)

N_REAL, NOISE_DIM, QF = 7, 32, 5


def features(a, qf=QF, exec_dsrl=None):
    a = np.asarray(a, np.float64)[..., :N_REAL]  # (N, H, 7)
    n = len(a)
    f = {"action": a.reshape(n, -1), "exec": a[:, :qf].reshape(n, -1), "grip": a[:, :qf, 6].reshape(n, -1)}
    if exec_dsrl:
        f["exec_dsrl"] = a[:, :exec_dsrl].reshape(n, -1)
    return f


def collect_states(pi0, venv, n_eps, rng):
    """Unsteered rollouts; returns a list of openpi input dicts (one per chunk) and success per episode."""
    # k = 0 with w = x_T is openpi's sample_actions(noise=x_T), i.e. the unsteered policy
    states, succ = [], []
    for e in range(n_eps):
        obs = venv.reset([0], [e % venv.n_init_states])[0]
        steps, done = 0, False
        while steps < venv.max_steps and not done:
            states.append(obs["pi0"])
            x_T = rng.standard_normal((1, pi0.horizon, NOISE_DIM)).astype(np.float32)
            a = pi0.infer([obs["pi0"]], x_T, np.zeros(1, np.int32), x_T)[0]
            L = min(QF, venv.max_steps - steps)
            obs, n, done = venv.step_chunk([0], [a[:L]])[0]
            steps += n
        succ.append(bool(done))
    return states, succ


def measure_state(pi0, obs, B, C, K, rng, w_layout="full", n_modes=3, exec_dsrl=None):
    """Open fraction O(k) per feature, and the within-x_T variance V(k) (mean_b sum_d Var_c) it is made of.
    w_layout 'full': w ~ iid N(0, I) on the whole noise; 'lowfreq': w = lowfreq_noise(x_T, z, n_modes), z ~ N(0, I),
    the DSRL agent's parameterization (only the low-frequency modes of the real channels move)."""
    x_T = rng.standard_normal((B, pi0.horizon, NOISE_DIM)).astype(np.float32)
    xT_rep = np.repeat(x_T, C, axis=0)
    if w_layout == "full":
        w = rng.standard_normal((B, C, pi0.horizon, NOISE_DIM)).astype(np.float32)
        w_flat = w.reshape(B * C, pi0.horizon, NOISE_DIM)
    else:
        from adsrl_pi0.rollout import lowfreq_noise

        z = rng.standard_normal((B * C, n_modes * N_REAL)).astype(np.float32)
        w_flat = lowfreq_noise(xT_rep, z, n_modes)
    obs_list = [obs] * (B * C)
    O, V, tv = {}, {}, None
    for k in range(K):
        a, _ = pi0.sample_normalized(obs_list, xT_rep, np.full(B * C, k, np.int32), w_flat)
        f = features(np.asarray(a), exec_dsrl=exec_dsrl)
        if k == 0:
            tv = {n: W.total_var(v) for n, v in f.items()}
        for n, v in f.items():
            v = v.reshape(1, B, C, -1)
            O.setdefault(n, []).append(float(W.open_fraction(v, tv[n])[0]))
            V.setdefault(n, []).append(float(v.var(-2, ddof=1).sum(-1).mean(-1)[0]))
    return {n: np.array(v) for n, v in O.items()}, {n: np.array(v) for n, v in V.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["pi05", "pi0", "smolvla"], default="pi05",
                   help="pi0 needs the .venv-pi0 env (DSRL-pi0 openpi fork); smolvla (exp36) the SmolVLA venv and a "
                        "LIBERO-Plus suite (plus:...)")
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--episodes", type=int, default=6)
    p.add_argument("--states_per_task", type=int, default=40)
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--C", type=int, default=16)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--w", choices=["full", "lowfreq"], default="full",
                   help="steering noise: full iid N(0, I), or lowfreq = the DSRL agent's z (lowfreq_noise, --n_modes)")
    p.add_argument("--n_modes", type=int, default=3)
    p.add_argument("--exec_dsrl", type=int, default=None,
                   help="add feature exec_dsrl = the first N steps (the part DSRL executes, its query_freq)")
    p.add_argument("--shift", type=float, default=1.0,
                   help="probe sampler time-grid shift (adsrl_pi0.sampler.shifted_times; pi0 / pi0.5 only). Applied to "
                        "the k-sweep only: the state rollouts always use the policy's own uniform grid")
    p.add_argument("--authority_only", action="store_true",
                   help="only k=0: save B*C fresh samples per state (auth_XXXX.pkl) for spread / Gaussian-null windows")
    a = p.parse_args()
    os.environ.setdefault("LIBERO_CONFIG_PATH", os.path.join(PI05_ROOT, ".libero"))
    from adsrl_pi0.env_pro import make_vec_env  # LIBERO, or LIBERO-PRO for a perturbed suite
    if a.model == "smolvla":
        from adsrl_smolvla.policy import SteeredSmolVLA

        pi0 = SteeredSmolVLA.load_model()
        K = pi0.num_steps
        env_kw = {"obs_format": "smolvla"}
    else:
        from adsrl_pi0.sampler import NUM_STEPS, SteeredPi0

        pi0 = SteeredPi0.load_model(a.model)
        K = NUM_STEPS
        env_kw = {}
    if a.shift != 1.0 and a.model == "smolvla":
        raise ValueError("--shift is pi0 / pi0.5 only (SmolVLA's sampler has no shifted grid)")
    if a.shift != 1.0:
        from adsrl_pi0.sampler import shifted_times

        t_grid = [float(t) for t in shifted_times(K, a.shift)[:K]]
    else:
        t_grid = [1.0 - j / K for j in range(K)]  # noise level t_k at the input of step k (t=1 noise)
    for task in a.tasks:
        d = os.path.join(a.out, f"{a.suite}_{task}")
        os.makedirs(d, exist_ok=True)
        rng = np.random.default_rng(a.seed + 1000 * task)
        venv = make_vec_env(1, task, suite=a.suite, seed=a.seed, **env_kw)
        t0 = time.time()
        if a.shift != 1.0:
            pi0.shift = 1.0  # rollouts on the policy's own grid
        states, succ = collect_states(pi0, venv, a.episodes, rng)
        venv.close()
        if a.shift != 1.0:
            pi0.shift = a.shift  # the k-sweep probe on the shifted grid
        idx = np.sort(rng.choice(len(states), size=min(a.states_per_task, len(states)), replace=False))
        meta = {"model": a.model, "suite": a.suite, "task": task, "prompt": states[0]["prompt"], "K": K, "t_grid": t_grid,
                "logsnr": [float(2 * np.log((1 - t) / t)) if 0 < t < 1 else None for t in t_grid],
                "shift": a.shift, "B": a.B, "C": a.C, "w": a.w, "n_modes": a.n_modes, "exec_dsrl": a.exec_dsrl, "base_success": float(np.mean(succ)), "n_states_pool": len(states),
                "state_index": idx.tolist(), "rollout_s": time.time() - t0}
        json.dump(meta, open(os.path.join(d, "meta_auth.json" if a.authority_only else "meta.json"), "w"), indent=1)
        print(f"[{a.suite} {task}] '{meta['prompt']}' base success {meta['base_success']:.2f}, {len(states)} chunks", flush=True)
        xk = np.arange(K, dtype=float)
        for i, si in enumerate(idx):
            if a.authority_only:
                path = os.path.join(d, f"auth_{i:04d}.pkl")
                if not os.path.exists(path):
                    n = a.B * a.C
                    w = rng.standard_normal((n, pi0.horizon, NOISE_DIM)).astype(np.float32)
                    s0, _ = pi0.sample_normalized([states[si]] * n, w, np.zeros(n, np.int32), w)
                    pickle.dump({"samples": np.asarray(s0)[..., :N_REAL].astype(np.float32), "chunk_index": int(si)},
                                open(path, "wb"))
                continue
            path = os.path.join(d, f"state_{i:04d}.pkl")
            if os.path.exists(path):
                continue
            t1 = time.time()
            O, V = measure_state(pi0, states[si], a.B, a.C, K, rng, a.w, a.n_modes, a.exec_dsrl)
            pickle.dump({"O": O, "V": V, "w": a.w, "chunk_index": int(si)}, open(path, "wb"))
            mids = {n: W.curve_stats(xk, 1 - np.asarray(v))["mid"] for n, v in O.items()}
            print(f"  state {i} (chunk {si}) mid k: " + " ".join(f"{n} {m:.2f}" for n, m in mids.items())
                  + f"  O_action {np.round(O['action'], 2).tolist()} ({time.time() - t1:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
