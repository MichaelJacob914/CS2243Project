"""DSRL on GR00T N1.5 (exp35) or pi0.5 (exp38, --policy pi05) / RoboCasa365 with the agent's noise injected at flow
step k.

    python train_adsrl_gr00t.py --task OpenDrawer --k 0 --seed 0 --logdir <dir>
    (the same command again resumes from <logdir>/checkpoint.pt)

Loop: DSRL-pi0's trajwise alternating loop (dsrl_pi0 examples/train_utils_sim.py, as adsrl_pi0): collect n_envs
episodes with the current agent (pure Gaussian z until the first update), add their chunk transitions, then take
(#new chunks * multi_grad_step) SAC updates once the buffer holds > start_online_updates transitions. Rewards: -1 per
chunk, 0 and mask 0 on the chunk that reaches success. env_steps count raw RoboCasa steps.
Scenes: training episode i uses reset seed 10000 + i; every eval uses seeds 0..eval_episodes-1 (held out).
Noise: the exp17 / exp12 low-frequency layout (adsrl_pi0 lowfreq_noise): every chunk draws full iid noise x_T (16, 32);
the agent's z (n_modes x 12 real channels) replaces the first n_modes DCT modes of each real channel of x_T, giving w;
z ~ N(0, I) reproduces the base policy's iid noise. The agent observes GR00T's features and x_T (w depends on x_T).
For k = 0, w is the initial noise; for k > 0, x_T drives steps j < k and w is injected at step k.
(DSRL-pi0's tiled layout, one 32-d row repeated over the horizon, gave 0/50 base success on OpenDrawer, against .44
with GR00T's iid noise: exp35 note, 2026-12-17.)
pi0.5 (--policy pi05, venv-pi05-robocasa, adsrl_pi0.robocasa.SteeredPi05RoboCasa): the same agent, buffer, rewards,
seeds and lowfreq layout; its policy constants (10 flow steps, 50-step chunks of 32-d noise, 12 real channels) come
from the policy object, and each chunk executes its first EXEC_STEPS = 5 actions (the fork's replan_steps) where GR00T
executes all 16. Agent features: PaliGemma prefix mean (2048) + normalized state (32).
Outputs in logdir: eval_summary.csv, train_log.csv, run_info.json, checkpoint.pt.
"""

import argparse
import csv
import json
import os
import socket
import time

import numpy as np
import torch

from adsrl_gr00t.agent import HybridSACAgent, ReplayBuffer, SACAgent
from adsrl_gr00t.env import RoboCasaVecEnv
from adsrl_gr00t.policy import lowfreq_noise

TRAIN_SEED0 = 10000


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--k", type=int, default=0, help="flow step of the agent's noise, 0..NUM_STEPS - 1 (fixed mode)")
    p.add_argument("--mode", choices=["fixed", "adaptive"], default="fixed",
                   help="adaptive: the agent picks k per chunk (agent.HybridSACAgent); --k is then unused")
    p.add_argument("--rho", type=float, default=0.5, help="adaptive: k-entropy target rho * log(NUM_STEPS)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--logdir", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--split", default="target")
    p.add_argument("--total_env_steps", type=int, default=300_000)
    p.add_argument("--n_envs", type=int, default=7)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--discount", type=float, default=0.999)
    p.add_argument("--multi_grad_step", type=int, default=20)
    p.add_argument("--start_online_updates", type=int, default=500)
    p.add_argument("--action_magnitude", type=float, default=2.5)
    p.add_argument("--num_qs", type=int, default=10)
    p.add_argument("--q_bound", type=int, default=0,
                   help="1: clip TD targets to the feasible return range [-1 / (1 - discount), 0] (rewards are -1 / 0)")
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 256])
    p.add_argument("--eval_every", type=int, default=50_000)
    p.add_argument("--eval_episodes", type=int, default=50)
    p.add_argument("--n_modes", type=int, default=3, help="DCT modes per real channel in the agent's z")
    p.add_argument("--eval_det", type=int, default=2, help="deterministic eval: 0 never, 1 at every eval, 2 at the end")
    p.add_argument("--eval_at_start", type=int, default=1, help="evaluate the base policy (Gaussian w) at step 0")
    p.add_argument("--ckpt_every", type=int, default=10_000, help="env steps between checkpoints (0: at evals only)")
    p.add_argument("--max_steps", type=int, default=0, help="debug: cap the episode length (0: task horizon)")
    p.add_argument("--policy", choices=["gr00t", "pi05"], default="gr00t")
    p.add_argument("--shift", type=float, default=1.0,
                   help="pi0.5 only: sampler time-grid shift (adsrl_pi0.sampler.shifted_times). 1.0 = the "
                        "policy's own uniform Euler grid. > 1 spends more steps at high noise, so step k sits at "
                        "a different noise level: the W2 test of whether the learnable steering window follows "
                        "the noise level or the chain fraction (exp_38, 2026-12-26).")
    p.add_argument("--agent_device", default="cuda", help="torch device of the SAC agent (pi05 venv: cpu torch)")
    return p.parse_args(), p


class Runner:
    """Runs batches of whole episodes; one GR00T backbone pass and one action-head pass per chunk for all envs."""

    def __init__(self, a, venv, pol):
        self.a, self.venv, self.pol = a, venv, pol
        self.max_steps = a.max_steps or venv.max_steps
        self.timing = dict(policy_s=0.0, agent_s=0.0, env_s=0.0)

    def agent_obs(self, feat, x_T):
        return np.concatenate([feat, x_T.reshape(len(x_T), -1)], 1)

    def draw_x_T(self, rng, n):
        return rng.standard_normal((n, self.pol.HORIZON, self.pol.NOISE_DIM)).astype(np.float32)

    def episodes(self, seeds, act_fn, rng):
        """One episode per seed, in parallel (len(seeds) <= n_envs). act_fn(agent_obs (B, D)) -> z (B, n_modes * 12)
        (adaptive mode: -> (k (B,), z)), or None for base Gaussian z (adaptive: with uniform k). Returns dicts: seed,
        aobs (chunks + 1 final, the final one None after success), w (the buffer action per chunk: z, or [onehot(k), z]
        in adaptive mode), success, steps."""
        ids = list(range(len(seeds)))
        t0 = time.perf_counter()
        cur = dict(zip(ids, self.venv.reset(ids, seeds)))
        self.timing["env_s"] += time.perf_counter() - t0
        eps = {i: dict(seed=int(s), aobs=[], w=[], success=False, steps=0) for i, s in zip(ids, seeds)}
        active = list(ids)
        while active:
            t0 = time.perf_counter()
            ctx, feat = self.pol.encode([cur[i] for i in active])
            x_T = self.draw_x_T(rng, len(active))
            aobs = self.agent_obs(feat, x_T)
            self.timing["policy_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            z_dim = self.a.n_modes * self.pol.N_REAL
            ks = np.full(len(active), self.a.k)
            if getattr(self.a, "mode", "fixed") == "adaptive":  # buffer action [onehot(k), w]; warm-up: uniform k, Gaussian w
                if act_fn is None:
                    ks = rng.integers(0, self.pol.NUM_STEPS, len(active))
                    w = rng.standard_normal((len(active), z_dim)).astype(np.float32)
                else:
                    ks, w = act_fn(aobs)
                stored = np.concatenate([np.eye(self.pol.NUM_STEPS, dtype=np.float32)[ks], w], 1)
            else:
                w = rng.standard_normal((len(active), z_dim)).astype(np.float32) if act_fn is None else act_fn(aobs)
                stored = w
            self.timing["agent_s"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            acts = self.pol.sample(ctx, x_T, ks, lowfreq_noise(x_T, w, self.a.n_modes))
            self.timing["policy_s"] += time.perf_counter() - t0
            chunks = []
            for j, i in enumerate(active):
                L = min(self.pol.EXEC_STEPS, self.max_steps - eps[i]["steps"])
                chunks.append({key: v[j, :L] for key, v in acts.items()})
            t0 = time.perf_counter()
            results = self.venv.step_chunk(active, chunks)
            self.timing["env_s"] += time.perf_counter() - t0
            still, finals = [], []
            for j, (i, (o, n, succ)) in enumerate(zip(active, results)):
                e = eps[i]
                e["aobs"].append(aobs[j])
                e["w"].append(stored[j])
                e["steps"] += n
                cur[i] = o
                if succ:
                    e["success"] = True
                    e["aobs"].append(None)
                elif e["steps"] >= self.max_steps:
                    finals.append(i)
                else:
                    still.append(i)
            if finals:  # time-out: the last transition bootstraps from the final observation
                _, feat = self.pol.encode([cur[i] for i in finals])
                x_T = self.draw_x_T(rng, len(finals))
                for i, ao in zip(finals, self.agent_obs(feat, x_T)):
                    eps[i]["aobs"].append(ao)
            active = still
        return [eps[i] for i in ids]


def transitions(e):
    n = len(e["w"])
    for t in range(n):
        last = t == n - 1
        done = last and e["success"]
        nxt = e["aobs"][t + 1]
        yield (e["aobs"][t], e["w"][t], 0.0 if done else -1.0, 0.0 if done else 1.0,
               np.zeros_like(e["aobs"][t]) if nxt is None else nxt)


def k_counts(eps, num_steps):
    """Adaptive mode: chunks per flow step over the episodes (buffer actions start with onehot(k))."""
    return np.sum([np.asarray(w[:num_steps]) for e in eps for w in e["w"]], 0)


def append_csv(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    a, parser = parse()
    os.makedirs(a.logdir, exist_ok=True)
    if a.policy == "gr00t":
        from adsrl_gr00t.policy import SteeredGr00t

        if a.shift != 1.0:
            raise ValueError("--shift is pi0.5 only (GR00T's sampler has no shifted grid)")
        pol = SteeredGr00t(a.model_path)
    else:
        from adsrl_pi0.robocasa import SteeredPi05RoboCasa

        pol = SteeredPi05RoboCasa()
        pol.pi.shift = a.shift
    NUM_STEPS, HORIZON, NOISE_DIM, N_REAL = pol.NUM_STEPS, pol.HORIZON, pol.NOISE_DIM, pol.N_REAL
    if not 0 <= a.k < NUM_STEPS:
        raise ValueError(f"--k must be in 0..{NUM_STEPS - 1}")
    venv = RoboCasaVecEnv(a.n_envs, a.task, a.split)
    runner = Runner(a, venv, pol)
    obs_dim = pol.FEATURE_DIM + HORIZON * NOISE_DIM
    z_dim = a.n_modes * N_REAL
    q_bounds = (-1.0 / (1.0 - a.discount), 0.0) if a.q_bound else None
    adaptive = a.mode == "adaptive"
    if adaptive:
        agent = HybridSACAgent(obs_dim, z_dim, NUM_STEPS, seed=a.seed, hidden=tuple(a.hidden), num_qs=a.num_qs,
                               magnitude=a.action_magnitude, discount=a.discount, rho=a.rho, q_bounds=q_bounds,
                               device=a.agent_device)
    else:
        agent = SACAgent(obs_dim, z_dim, seed=a.seed, hidden=tuple(a.hidden), num_qs=a.num_qs,
                         magnitude=a.action_magnitude, discount=a.discount, q_bounds=q_bounds, device=a.agent_device)
    # chunks are EXEC_STEPS env steps except the last of an episode: total_env_steps / 8 (GR00T: 16-step chunks), or
    # / EXEC_STEPS (pi0.5: 5), + 10k is never overwritten
    steps_per_chunk = 8 if a.policy == "gr00t" else pol.EXEC_STEPS
    buffer = ReplayBuffer(a.total_env_steps // steps_per_chunk + 10_000, obs_dim, (NUM_STEPS if adaptive else 0) + z_dim,
                          a.seed)
    rng = np.random.default_rng([a.seed, 35])
    st = dict(env_steps=0, episodes=0, next_eval=a.eval_every, last_ckpt=0, evals_done=0, started_updates=False)
    ckpt = os.path.join(a.logdir, "checkpoint.pt")
    if os.path.exists(ckpt):
        s = torch.load(ckpt, weights_only=False)
        # options added after a run started are absent from its checkpoint; they must be at their default
        added = {k: v for k, v in vars(a).items() if k not in s["args"]}
        if s["args"] != {k: v for k, v in vars(a).items() if k in s["args"]} or any(
                v != parser.get_default(k) for k, v in added.items()):
            raise RuntimeError(f"config differs from the checkpoint's: {s['args']} vs {vars(a)}")
        agent.load_state_dict(s["agent"])
        buffer.load(s["buffer"])
        rng.bit_generator.state = s["rng"]
        st = s["st"]
        print(f"resumed at env_steps={st['env_steps']} grad_steps={agent.steps}", flush=True)
    else:
        with open(os.path.join(a.logdir, "run_info.json"), "w") as f:
            json.dump(dict(args=vars(a), host=socket.gethostname(), max_steps=runner.max_steps,
                           obs_dim=obs_dim), f, indent=2)
    t_start = time.time()

    def checkpoint():
        tmp = ckpt + ".tmp"
        torch.save(dict(args=vars(a), agent=agent.state_dict(), buffer=buffer.state(), rng=rng.bit_generator.state,
                        st=st), tmp)
        os.replace(tmp, ckpt)
        st["last_ckpt"] = st["env_steps"]

    def evaluate(mode):
        """mode: base (Gaussian w), stoch, det. Own RNGs fixed by (seed, eval index, mode): training is unaffected."""
        mi = ["base", "stoch", "det"].index(mode)
        erng = np.random.default_rng([a.seed, 456, st["evals_done"], mi])
        gen = torch.Generator(device=a.agent_device).manual_seed(a.seed * 1000 + 456 + 10 * st["evals_done"] + mi)
        act = None if mode == "base" else (lambda o: agent.act(o, deterministic=mode == "det", gen=gen))
        if adaptive and mode == "base":  # the base policy exactly: Gaussian noise at k = 0
            act = lambda o: (np.zeros(len(o), int), erng.standard_normal((len(o), z_dim)).astype(np.float32))  # noqa
        seeds = list(range(a.eval_episodes))
        eps = []
        t0 = time.time()
        for s in range(0, len(seeds), a.n_envs):
            eps += runner.episodes(seeds[s:s + a.n_envs], act, erng)
        succ = [e["success"] for e in eps]
        row = dict(env_steps=st["env_steps"], mode=mode, success=float(np.mean(succ)), n=len(succ),
                   mean_len_success=float(np.mean([e["steps"] for e in eps if e["success"]] or [np.nan])),
                   grad_steps=agent.steps, wall_h=(time.time() - t_start) / 3600, seconds=time.time() - t0,
                   successes="".join("1" if x else "0" for x in succ))
        if adaptive:
            row["k_hist"] = "/".join(str(int(c)) for c in k_counts(eps, NUM_STEPS))
        append_csv(os.path.join(a.logdir, "eval_summary.csv"), row)
        print(f"[eval {mode}] env_steps={st['env_steps']} success={row['success']:.3f} n={len(succ)} "
              f"({row['seconds']:.0f}s)", flush=True)
        if adaptive:
            print(f"[eval {mode}] k_hist {row['k_hist']}", flush=True)

    if st["env_steps"] == 0 and st["evals_done"] == 0 and a.eval_at_start:
        evaluate("base")
        st["evals_done"] += 1
        checkpoint()
    while st["env_steps"] < a.total_env_steps:
        t0 = time.time()
        seeds = [TRAIN_SEED0 + st["episodes"] + i for i in range(a.n_envs)]
        act = (lambda o: agent.act(o)) if st["started_updates"] else None
        eps = runner.episodes(seeds, act, rng)
        t_collect = time.time() - t0
        st["episodes"] += len(eps)
        n_new = 0
        for e in eps:
            st["env_steps"] += e["steps"]
            for tr in transitions(e):
                buffer.insert(*tr)
                n_new += 1
        t0 = time.time()
        info = {}
        if len(buffer) > a.start_online_updates:
            st["started_updates"] = True
            for _ in range(n_new * a.multi_grad_step):
                info = agent.update(buffer.sample(a.batch_size))
        t_update = time.time() - t0
        row = dict(env_steps=st["env_steps"], episodes=st["episodes"], grad_steps=agent.steps, buffer=len(buffer),
                   train_succ=float(np.mean([e["success"] for e in eps])), collect_s=round(t_collect, 1),
                   update_s=round(t_update, 1), wall_h=round((time.time() - t_start) / 3600, 3), **info)
        if adaptive:
            row["k_hist"] = "/".join(str(int(c)) for c in k_counts(eps, NUM_STEPS))
        append_csv(os.path.join(a.logdir, "train_log.csv"), row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
        if st["env_steps"] >= st["next_eval"] or st["env_steps"] >= a.total_env_steps:
            evaluate("stoch")
            if a.eval_det == 1 or (a.eval_det == 2 and st["env_steps"] >= a.total_env_steps):
                evaluate("det")
            st["evals_done"] += 1
            st["next_eval"] += a.eval_every
            checkpoint()
        elif a.ckpt_every and st["env_steps"] - st["last_ckpt"] >= a.ckpt_every:
            checkpoint()
    print(f"[timing] {runner.timing}", flush=True)
    venv.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
