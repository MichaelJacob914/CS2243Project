"""Re-evaluate a finished DSRL checkpoint at a larger episode count, without touching the training code.

Why it exists. The per-task steering window on RoboCasa is unresolved purely for want of evaluation precision:
each success rate in `eval_summary.csv` is 50 episodes (+-.07), and the half-gain point is interpolated through
four or five of them, so the pairwise task differences all straddle zero (exp_38, 2026-12-25 20:20). Four times
the episodes halves every interval. That needs no retraining -- only the final checkpoints, which we have.

Why it is a separate file rather than a flag on `train_adsrl_gr00t.py`: live training jobs import that module
and would pick up any edit on their next requeue, and the project rule is not to change a started run's source.
Everything heavy is imported from it, so nothing is reimplemented except the ~15-line evaluation loop, and
`--parity` checks that loop against the recorded result before any new number is believed.

Scene seeds are `range(eval_episodes)`, as in training, so 200 episodes is a superset of the recorded 50.
Results go to a NEW csv under --out; the run directory is read, never written.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from adsrl_gr00t.agent import HybridSACAgent, SACAgent          # noqa: E402
from adsrl_gr00t.env import RoboCasaVecEnv                      # noqa: E402
from train_adsrl_gr00t import Runner, append_csv                # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--logdir", required=True, help="a finished run's directory (read only)")
    p.add_argument("--out", required=True, help="csv to append the new evaluations to")
    p.add_argument("--eval_episodes", type=int, default=200)
    p.add_argument("--modes", default="stoch", help="comma-separated: stoch, det, base")
    p.add_argument("--evals_done", type=int, default=None,
                   help="the eval index to reproduce the RNG of; default: the checkpoint's last completed eval")
    p.add_argument("--parity", action="store_true",
                   help="run eval_episodes episodes and compare the first 50 outcomes with eval_summary.csv")
    return p.parse_args()


def build(args, logdir):
    """Rebuild policy, env, runner and agent exactly as train_adsrl_gr00t.main does, from the stored args."""
    class A:  # the trainer's helpers read attributes off the args namespace
        pass
    a = A()
    a.__dict__.update(args)
    if a.policy == "gr00t":
        from adsrl_gr00t.policy import SteeredGr00t
        pol = SteeredGr00t(a.model_path)
    else:
        from adsrl_pi0.robocasa import SteeredPi05RoboCasa
        pol = SteeredPi05RoboCasa()
        # The run's own sampler grid (W1/W2). Runs started before --shift existed have no such arg and get 1.0,
        # the uniform grid they trained with, so every earlier evaluation is unchanged.
        pol.pi.shift = getattr(a, "shift", 1.0)
    venv = RoboCasaVecEnv(a.n_envs, a.task, a.split)
    runner = Runner(a, venv, pol)
    obs_dim = pol.FEATURE_DIM + pol.HORIZON * pol.NOISE_DIM
    z_dim = a.n_modes * pol.N_REAL
    q_bounds = (-1.0 / (1.0 - a.discount), 0.0) if a.q_bound else None
    adaptive = a.mode == "adaptive"
    if adaptive:
        agent = HybridSACAgent(obs_dim, z_dim, pol.NUM_STEPS, seed=a.seed, hidden=tuple(a.hidden), num_qs=a.num_qs,
                               magnitude=a.action_magnitude, discount=a.discount, rho=a.rho, q_bounds=q_bounds,
                               device=a.agent_device)
    else:
        agent = SACAgent(obs_dim, z_dim, seed=a.seed, hidden=tuple(a.hidden), num_qs=a.num_qs,
                         magnitude=a.action_magnitude, discount=a.discount, q_bounds=q_bounds, device=a.agent_device)
    return a, pol, venv, runner, agent, z_dim, adaptive


def run_eval(a, runner, agent, z_dim, adaptive, mode, evals_done, n_episodes):
    """The evaluation of train_adsrl_gr00t.main.evaluate, with its seeding, for n_episodes scenes."""
    mi = ["base", "stoch", "det"].index(mode)
    erng = np.random.default_rng([a.seed, 456, evals_done, mi])
    gen = torch.Generator(device=a.agent_device).manual_seed(a.seed * 1000 + 456 + 10 * evals_done + mi)
    act = None if mode == "base" else (lambda o: agent.act(o, deterministic=mode == "det", gen=gen))
    if adaptive and mode == "base":
        act = lambda o: (np.zeros(len(o), int), erng.standard_normal((len(o), z_dim)).astype(np.float32))  # noqa
    seeds = list(range(n_episodes))
    eps, t0 = [], time.time()
    for s in range(0, len(seeds), a.n_envs):
        eps += runner.episodes(seeds[s:s + a.n_envs], act, erng)
    succ = [e["success"] for e in eps]
    return succ, time.time() - t0


def recorded(logdir, mode):
    """The last recorded success string for this mode, or None."""
    path = os.path.join(logdir, "eval_summary.csv")
    rows = [r for r in csv.DictReader(open(path)) if r["mode"] == mode and r.get("successes")]
    return rows[-1]["successes"] if rows else None


def already_scored(out, run):
    """Modes of this run already present in the output csv, so a requeued job resumes instead of redoing."""
    if not os.path.exists(out):
        return set()
    with open(out) as f:
        return {r["mode"] for r in csv.DictReader(f) if r["run"] == run}


def main():
    args = parse()
    ckpt = torch.load(os.path.join(args.logdir, "checkpoint.pt"), weights_only=False)
    a, pol, venv, runner, agent, z_dim, adaptive = build(ckpt["args"], args.logdir)
    agent.load_state_dict(ckpt["agent"])
    evals_done = args.evals_done if args.evals_done is not None else ckpt["st"]["evals_done"] - 1
    name = os.path.basename(os.path.normpath(args.logdir))
    print(f"{name}: task={a.task} k={a.k} seed={a.seed} env_steps={ckpt['st']['env_steps']} "
          f"evals_done={evals_done} -> {args.eval_episodes} episodes", flush=True)

    done = already_scored(args.out, name)
    for mode in args.modes.split(","):
        if mode in done:
            print(f"[skip {mode}] already in {args.out}", flush=True)
            continue
        succ, secs = run_eval(a, runner, agent, z_dim, adaptive, mode, evals_done, args.eval_episodes)
        s = "".join("1" if x else "0" for x in succ)
        if args.parity:
            old = recorded(args.logdir, mode)
            if old is None:
                print(f"[parity {mode}] no recorded evaluation to compare with")
            else:
                same = s[:len(old)] == old
                print(f"[parity {mode}] first {len(old)} episodes {'MATCH' if same else 'DIFFER'} the recorded run"
                      f" ({sum(int(c) for c in s[:len(old)]) / len(old):.3f} vs "
                      f"{sum(int(c) for c in old) / len(old):.3f})", flush=True)
        append_csv(args.out, dict(run=name, task=a.task, k=a.k, seed=a.seed, env_steps=ckpt["st"]["env_steps"],
                                  mode=mode, success=float(np.mean(succ)), n=len(succ), seconds=round(secs),
                                  successes=s))
        print(f"[eval {mode}] success={np.mean(succ):.3f} n={len(succ)} ({secs:.0f}s)", flush=True)
    venv.close()
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
