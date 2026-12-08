"""exp22: pre-deployment estimates of the best single steering step for branch-and-select on D3IL Avoid.

Uses only the frozen policy, the simulator for UNSTEERED rollouts, and the deployment energy evaluated open loop (no
steered rollouts):
1. States: --state_eps unsteered episodes (same x_T stream as exp21 episodes 0..); every chunk start while the energy is
   active (robot below the level-3 line) is kept: obs, desired position, (episode, chunk).
2. For each step k = 0..K-1, 32 candidates per state exactly as exp21's select draws them (candidate 0 = the
   unsteered chunk, 1..31 re-noised at k; nested, so the first N are the N-candidate draw). For every target gap and
   N in --ns: the energy-argmin candidate gives
     push   mean executed-action change vs candidate 0 (env units, exp21's disp) over states,
     gain   relative energy drop mean(e0 - e_sel) / mean(e0),
     risk   fraction of states whose selected desired path enters an obstacle radius (+ --risk_margin),
   and per k (energy-free) spread = mean |a_j - a_0| over the 31 re-noised candidates.
Writes OUT/estimates.csv (policy, mode, N, k, push, gain, risk, risk0, spread, n_states).
    python scripts/exp22/avoid_estimators.py --policy avoid_m1 --modes 5 6 --out <dir>"""

import argparse
import csv
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp21"))
import avoid_guidance as ag  # noqa: E402

NMAX = 32


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="avoid_m1", choices=ag.POLICIES)
    p.add_argument("--modes", type=int, nargs="+", default=[5, 6])
    p.add_argument("--ns", type=int, nargs="+", default=[2, 3, 4, 6, 8, 12, 16, 32])
    p.add_argument("--state_eps", type=int, default=64)
    p.add_argument("--risk_margin", type=float, default=0.01)
    p.add_argument("--n_envs", type=int, default=13)
    p.add_argument("--batch", type=int, default=256, help="states per candidate batch")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--obstacle_weight", type=float, default=0.0,
                   help="exp24: obstacle term in the selection energy, as in avoid_guidance.py (0 = attractor only)")
    p.add_argument("--obstacle_margin", type=float, default=0.04)
    p.add_argument("--mcq_ckpt", default=None, help="exp27: selection energy = base-policy MC critic (one gap per run)")
    p.add_argument("--mcq_beta", type=float, default=0.0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", required=True)
    return p.parse_args()


def collect_states(st, venv, n_eps):
    """Unsteered rollouts of episodes 0..n_eps-1; returns the active chunk-start states."""
    queue, live, states = list(range(n_eps)), {}, []

    def start(i):
        e = queue.pop(0)
        obs, s = venv.reset([i], [e])[0]
        live[i] = dict(e=e, obs=obs, s=s, steps=0, chunk=0)

    for i in range(min(venv.n, n_eps)):
        start(i)
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        act = np.array([float(ep["s"]["pos"][1] < ag.L3_Y) for ep in eps], np.float32)
        states += [(ep["obs"], ep["s"]["des"], ep["e"], ep["chunk"]) for ep, on in zip(eps, act) if on]
        x_T = st.x_T([ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        a_u = ag.sample(st, "base", [ep["obs"] for ep in eps], [ep["s"]["des"] for ep in eps], act, x_T,
                        [ep["e"] for ep in eps], [ep["chunk"] for ep in eps])[0]
        res = venv.step_chunk(ids, list(a_u.numpy()))
        for (i, ep), (obs, s, n, success, collided, _) in zip(zip(ids, eps), res):
            ep["obs"], ep["s"], ep["steps"], ep["chunk"] = obs, s, ep["steps"] + n, ep["chunk"] + 1
            if success or collided or ep["steps"] >= ag.MAX_STEPS:
                del live[i]
                if queue:
                    start(i)
    return states


@torch.no_grad()
def candidates(st, states, k):
    """(S, NMAX, H, 2) candidate chunks (model space) at step k, drawn as exp21's select draws them."""
    obs = torch.tensor(np.stack([s[0] for s in states]))
    eps, chunks = [s[2] for s in states], [s[3] for s in states]
    S = len(states)
    x_T = st.x_T(eps, chunks)
    w = torch.tensor(np.stack([np.random.default_rng([st.seed, e, c, 99]).standard_normal((NMAX, ag.H, 2))
                               for e, c in zip(eps, chunks)]), dtype=torch.float32)
    w[:, 0] = x_T
    kk = torch.full((S, NMAX), k, dtype=torch.long)
    kk[:, 0] = 0
    acts = ag.steered_ddim_sample(st.model, {"state": obs.repeat_interleave(NMAX, 0)}, x_T.repeat_interleave(NMAX, 0),
                                  kk.flatten(), w.flatten(0, 1))
    return acts.view(S, NMAX, ag.H, 2)


def path_hits(st, acts, des, margin):
    """(M,) whether the desired path of each chunk enters an obstacle's radius + margin."""
    P = des[:, None, :] + torch.cumsum(st.unnorm(acts), dim=1)
    return ((P[:, :, None, :] - ag.OBST_XY).norm(dim=-1) < ag.OBST_R + margin).any(dim=(1, 2))


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    st = ag.Steer(SimpleNamespace(policy=a.policy, mode=a.modes[0], alpha=1.0, seed=a.seed,
                                  obstacle_weight=a.obstacle_weight, obstacle_margin=a.obstacle_margin,
                                  value_ckpt=None, mcq_ckpt=a.mcq_ckpt, mcq_beta=a.mcq_beta))
    venv = ag.AvoidVecEnv(a.n_envs, ag.norm_path(a.policy))
    t0 = time.time()
    states = collect_states(st, venv, a.state_eps)
    venv.close()
    print(f"[states] {len(states)} active chunk starts from {a.state_eps} episodes ({time.time() - t0:.0f}s)", flush=True)
    des_all = torch.tensor(np.stack([s[1] for s in states]))
    obs_all = torch.tensor(np.stack([s[0] for s in states]))  # energy(obs) since exp26 (learned critics)
    rows = []
    for k in range(st.K):
        acts = torch.cat([candidates(st, states[i:i + a.batch], k) for i in range(0, len(states), a.batch)])
        S = len(states)
        u = st.unnorm(acts.flatten(0, 1)).view(S, NMAX, ag.H, 2)
        dist = (u - u[:, :1]).norm(dim=-1).mean(dim=-1)  # (S, NMAX) mean per-step change vs candidate 0
        spread = float(dist[:, 1:].mean())
        des_rep = des_all.repeat_interleave(NMAX, 0)
        obs_rep = obs_all.repeat_interleave(NMAX, 0)
        hits = path_hits(st, acts.flatten(0, 1), des_rep, a.risk_margin).view(S, NMAX)
        for m in a.modes:
            st.x_star = ag.GAP_X[m]
            e = st.energy(acts.flatten(0, 1), des_rep, torch.ones(S * NMAX), obs_rep).view(S, NMAX)
            for N in a.ns:
                idx = e[:, :N].argmin(dim=1)
                ar = torch.arange(S)
                rows.append(dict(policy=a.policy, mode=m, N=N, k=k, push=float(dist[ar, idx].mean()),
                                 gain=float((e[:, 0] - e[ar, idx]).mean() / e[:, 0].mean()),
                                 risk=float(hits[ar, idx].float().mean()), risk0=float(hits[:, 0].float().mean()),
                                 spread=spread, n_states=S))
        print(f"[k{k}] spread {spread * 1e3:.2f}e-3 ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(a.out, "estimates.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", os.path.join(a.out, "estimates.csv"), flush=True)


if __name__ == "__main__":
    main()
