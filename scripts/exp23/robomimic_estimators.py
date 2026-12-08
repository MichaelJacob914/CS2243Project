"""exp23: pre-deployment estimates for robomimic branch-and-select (the counterpart of scripts/exp22/avoid_estimators.py).

Uses only the frozen policy, the simulator for UNSTEERED rollouts and the exp20 attractor energy evaluated open loop:
1. States: unsteered episodes 0..--state_eps-1 (reset seed --seed0 + e, x_T seed (--seed, e, c): exp23's base
   episodes); every chunk start where some arm's attractor is on is kept (obs, positions, active arms, e, c).
2. For each step k, 32 nested candidates per state drawn as Guide.select draws them (candidate 0 = the unsteered
   chunk, 1..31 re-noised at k with noise seeded (--seed, e, c, 99); the first N are the N-candidate draw). Per N in
   --ns the energy-argmin candidate gives
     push    mean executed-action change vs candidate 0 (env units, exp23's disp) over states,
     gain    relative energy drop mean(e0 - e_sel) / mean(e0) (active arms),
   and per k (energy-free) spread = mean change of candidates 1..31 vs candidate 0.
Writes OUT/estimates.csv (policy, N, k, push, gain, spread, n_states). --check S compares the first S states'
selection with Guide.select itself (must be identical) before anything else.
    python scripts/exp23/robomimic_estimators.py --task can --gate <exp20 gate dir> --out <dir>"""

import argparse
import csv
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp19"))
import robomimic_guidance as rg  # noqa: E402

NMAX = 32


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=sorted(rg.GUIDE_TASKS))
    p.add_argument("--gate", required=True)
    p.add_argument("--ns", type=int, nargs="+", default=[2, 4, 8, 16, 32])
    p.add_argument("--state_eps", type=int, default=200)
    p.add_argument("--n_envs", type=int, default=7)
    p.add_argument("--batch", type=int, default=512, help="states per candidate batch")
    p.add_argument("--check", type=int, default=64, help="states checked against Guide.select")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    return p.parse_args()


def collect_states(g, venv, a):
    """Unsteered rollouts (exp23 base episodes); returns the chunk starts with an active attractor."""
    queue, live, states = list(range(a.state_eps)), {}, []
    arms = g.spec["arms"]

    def start(i):
        e = queue.pop(0)
        obs, pos = venv.reset([i], [a.seed0 + e])[0]
        live[i] = dict(e=e, obs=obs, pos=pos, z0=[pos[t][2] for _, t, _ in arms], lifted=[False] * len(arms),
                       steps=0, chunk=0)

    for i in range(min(venv.n, len(queue))):
        start(i)
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        act = np.array([[0.0 if l else 1.0 for l in ep["lifted"]] for ep in eps], np.float32)
        states += [(ep["obs"], ep["pos"], act[j], ep["e"], ep["chunk"]) for j, ep in enumerate(eps) if act[j].any()]
        x_T = g.x_T(a.seed, [ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        a_u = g([ep["obs"] for ep in eps], [ep["pos"] for ep in eps], act, x_T, "base", 0.0)[0]
        for (i, ep), (obs, pos, n, success) in zip(zip(ids, eps), venv.step_chunk(ids, list(a_u))):
            ep["obs"], ep["pos"], ep["steps"], ep["chunk"] = obs, pos, ep["steps"] + n, ep["chunk"] + 1
            for r, (_, t, _) in enumerate(arms):
                ep["lifted"][r] = ep["lifted"][r] or float(pos[t][2]) > ep["z0"][r] + rg.LIFT
            if success or ep["steps"] >= g.spec["max_steps"]:
                del live[i]
                if queue:
                    start(i)
    return states


@torch.no_grad()
def candidates(g, states, k):
    """(S, NMAX, H, A) candidate chunks (model space) at step k and their (S, NMAX) active-arm energies, drawn as
    Guide.select draws them."""
    obs, pos, act = [s[0] for s in states], [s[1] for s in states], np.stack([s[2] for s in states])
    eps, chunks = [s[3] for s in states], [s[4] for s in states]
    S, H, A = len(states), g.H, g.model.action_dim
    x_T = g.x_T(g.seed, eps, chunks)
    w = torch.tensor(np.stack([np.random.default_rng([g.seed, e, c, 99]).standard_normal((NMAX, H, A))
                               for e, c in zip(eps, chunks)]), dtype=torch.float32)
    w[:, 0] = x_T
    kk = torch.full((S, NMAX), k, dtype=torch.long)
    kk[:, 0] = 0
    cond = {"state": torch.tensor(np.stack(obs)).repeat_interleave(NMAX, 0)}
    acts = rg.steered_ddim_sample(g.model, cond, x_T.repeat_interleave(NMAX, 0), kk.flatten(), w.flatten(0, 1))
    eef = torch.tensor(np.stack([[p[e] for e, _, _ in g.spec["arms"]] for p in pos])).repeat_interleave(NMAX, 0)
    tgt = torch.tensor(np.stack([[p[t] for _, t, _ in g.spec["arms"]] for p in pos])).repeat_interleave(NMAX, 0)
    e = rg.attractor_energy(acts, g.unnorm, eef, tgt, torch.tensor(act).repeat_interleave(NMAX, 0), g.dims,
                            g.pos_scale).view(S, NMAX)
    return acts.view(S, NMAX, H, A), e


def check_against_select(g, states, ks, ns):
    """The energy-argmin of the first N candidates must be exactly the chunk Guide.select executes."""
    obs, pos, act = [s[0] for s in states], [s[1] for s in states], np.stack([s[2] for s in states])
    eps, chunks = [s[3] for s in states], [s[4] for s in states]
    x_T = g.x_T(g.seed, eps, chunks)
    for k in ks:
        acts, e = candidates(g, states, k)
        for n in ns:
            ref = torch.tensor(g.select(obs, pos, act, x_T, k, n, eps, chunks)[0])
            mine = acts[torch.arange(len(states)), e[:, :n].argmin(dim=1)]
            diff = float((ref - mine).abs().max())
            assert diff < 1e-5, f"k{k} N{n}: candidate draw differs from Guide.select (max |diff| {diff:.2e})"
    print(f"[check] Guide.select reproduced on {len(states)} states, k {ks}, N {ns}", flush=True)


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    g = rg.Guide(SimpleNamespace(task=a.task, gate=a.gate, alpha=1.0, seed=a.seed))
    venv = rg.GuideVecEnv(a.task, a.n_envs)
    t0 = time.time()
    states = collect_states(g, venv, a)
    venv.close()
    print(f"[states] {len(states)} active chunk starts from {a.state_eps} episodes ({time.time() - t0:.0f}s)",
          flush=True)
    if a.check:
        check_against_select(g, states[:a.check], [0, g.K // 2, g.K - 1], [2, NMAX])
    rows = []
    for k in range(g.K):
        parts = [candidates(g, states[i:i + a.batch], k) for i in range(0, len(states), a.batch)]
        acts, e = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        S = len(states)
        u = g.unnorm(acts.flatten(0, 1)).view_as(acts)
        dist = (u - u[:, :1]).norm(dim=-1).mean(dim=-1)  # (S, NMAX) mean per-action change vs candidate 0
        spread = float(dist[:, 1:].mean())
        ar = torch.arange(S)
        for N in a.ns:
            idx = e[:, :N].argmin(dim=1)
            rows.append(dict(policy=a.task, N=N, k=k, push=float(dist[ar, idx].mean()),
                             gain=float((e[:, 0] - e[ar, idx]).mean() / e[:, 0].mean()), spread=spread, n_states=S))
        print(f"[k{k}] spread {spread:.4f} ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(a.out, "estimates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.join(a.out, "estimates.csv"), flush=True)


if __name__ == "__main__":
    main()
