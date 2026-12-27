"""exp35: value-guided selection at flow step k with a trained DSRL critic (V-GPS-style reranking), evaluation only.

For each chunk, N candidate z are drawn, scored with the run's critic Q(s, z) (mean of its ensemble, as in training), and
the argmax is used. Candidates:
  gauss  z ~ N(0, I), the base policy's own noise distribution (pure selection, no actor);
  actor  z from the run's stochastic actor (actor + critic rerank).
N = 1 with gauss reproduces the base policy; N = 1 with actor reproduces the stochastic DSRL eval.
Same held-out scenes as the training evals (reset seeds 0..episodes-1). Appends one row per (run, cand, N) to --out.

Usage (GPU): python scripts/exp35/eval_select.py --runs <logdir> [...] --cands gauss actor --N 8 --out <csv>
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from adsrl_gr00t.agent import SACAgent  # noqa: E402
from adsrl_gr00t.env import RoboCasaVecEnv  # noqa: E402
from adsrl_gr00t.policy import FEATURE_DIM, HORIZON, N_REAL, NOISE_DIM, SteeredGr00t  # noqa: E402
from train_adsrl_gr00t import Runner  # noqa: E402


def load_agent(logdir):
    s = torch.load(os.path.join(logdir, "checkpoint.pt"), weights_only=False, map_location="cpu")
    a = argparse.Namespace(**s["args"])
    agent = SACAgent(FEATURE_DIM + HORIZON * NOISE_DIM, a.n_modes * N_REAL, seed=a.seed, hidden=tuple(a.hidden),
                     num_qs=a.num_qs, magnitude=a.action_magnitude, discount=a.discount)
    agent.load_state_dict(s["agent"])
    return a, agent, s["st"]["env_steps"]


def selector(agent, cand, N, z_dim, gen):
    @torch.no_grad()
    def act(aobs):
        obs = torch.as_tensor(aobs, device="cuda").repeat_interleave(N, 0)
        if cand == "gauss":
            z = torch.randn((len(obs), z_dim), device="cuda", generator=gen)
        else:
            z, _ = agent._sample(obs, gen=gen)
        q = agent.critic(obs, z).mean(0).view(-1, N)
        best = q.argmax(1)
        return z.view(-1, N, z_dim)[torch.arange(len(best), device="cuda"), best].cpu().numpy()
    return act


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="training logdirs (checkpoint.pt at 300k)")
    p.add_argument("--model_path", required=True)
    p.add_argument("--cands", nargs="+", default=["gauss", "actor"])
    p.add_argument("--N", type=int, nargs="+", default=[8])
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--n_envs", type=int, default=7)
    p.add_argument("--out", required=True)
    o = p.parse_args()

    pol = SteeredGr00t(o.model_path)
    done = set()
    if os.path.exists(o.out):
        done = {(r["run"], r["cand"], int(r["N"])) for r in csv.DictReader(open(o.out))}
    for logdir in o.runs:
        a, agent, env_steps = load_agent(logdir)
        run = os.path.basename(logdir.rstrip("/"))
        todo = [(c, n) for c in o.cands for n in o.N if (run, c, n) not in done]
        if not todo:
            continue
        a.n_envs, a.max_steps = o.n_envs, 0
        venv = RoboCasaVecEnv(o.n_envs, a.task, a.split)
        runner = Runner(a, venv, pol)
        for ci, (cand, N) in enumerate(todo):
            seed_tag = ["gauss", "actor"].index(cand)
            erng = np.random.default_rng([a.seed, 789, seed_tag, N])
            gen = torch.Generator(device="cuda").manual_seed(a.seed * 1000 + 789 + 10 * seed_tag + N)
            act = selector(agent, cand, N, a.n_modes * N_REAL, gen)
            t0, eps = time.time(), []
            seeds = list(range(o.episodes))
            for s in range(0, len(seeds), o.n_envs):
                eps += runner.episodes(seeds[s:s + o.n_envs], act, erng)
            succ = [e["success"] for e in eps]
            row = dict(run=run, task=a.task, k=a.k, seed=a.seed, env_steps=env_steps, cand=cand, N=N,
                       success=float(np.mean(succ)), n=len(succ), seconds=round(time.time() - t0),
                       successes="".join("1" if x else "0" for x in succ))
            new = not os.path.exists(o.out)
            with open(o.out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"{run} {cand} N={N} success={row['success']:.2f} ({row['seconds']}s)", flush=True)
        venv.close()


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
