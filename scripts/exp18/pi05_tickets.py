"""exp18: constant-noise "tickets" for pi0.5 on LIBERO-PRO, injected at denoising step k, and their transfer.

A ticket is one fixed noise z, the same for every state and chunk (Golden Ticket, Patil et al., arXiv 2603.15757,
searched there at the initial noise only). Here it enters at steering step k: the chunk is sampled as in fixed-k DSRL
(fresh x_T, the plain sampler up to step k, then x_k = t_k w + (1 - t_k) a_hat_{k-1}) with w = lowfreq_noise(x_T, z):
the first n_modes DCT modes of the 7 real action channels are z, the rest comes from x_T (n_modes = 10 = pi0.5's
horizon: the whole real-channel noise is z). k = 0 is the Golden Ticket; larger k keeps the base policy's
state-dependent decisions made before step k and fixes only the rest.

Protocol (one run = one suite, one k):
  1. search: n_tickets random tickets z ~ N(0, I); each runs eps_per_task episodes on every search task, from
     init states in [0, split); all tickets use the same init states. Base policy (no ticket) on the same states.
  2. pick: the shared ticket = best mean success over the search tasks; per-task tickets = best on each task.
  3. eval on held-out init states [split, 50) of every eval task: base, the top_shared shared tickets, and each
     per-task ticket on its own task. Eval tasks outside the search set measure zero-shot transfer.
Outputs in --out: tickets.npy, search.csv (ticket, task, successes, episodes), eval.csv (label, ticket, task,
successes, episodes), meta.json. Phases already written are skipped (requeue-safe at phase granularity).

    python scripts/exp18/pi05_tickets.py --suite libero_object_temp_x0.3 --search_tasks 0 1 2 5 6 9 \
        --eval_tasks 0 1 2 3 4 5 6 7 8 9 --k 0 --out <dir>
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from adsrl_pi0.rollout import N_REAL, dct_basis, run_episodes  # noqa: E402

QUERY_FREQ = 10  # exp12 recipe (pi0.5 chunk of 10, all executed)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--search_tasks", type=int, nargs="+", required=True)
    p.add_argument("--eval_tasks", type=int, nargs="+", required=True)
    p.add_argument("--k", type=int, required=True, help="steering step the ticket is injected at (0 = initial noise)")
    p.add_argument("--n_modes", type=int, default=10, help="DCT modes per real channel set by the ticket (10 = all)")
    p.add_argument("--n_tickets", type=int, default=64)
    p.add_argument("--eps_per_task", type=int, default=4, help="search episodes per ticket and task")
    p.add_argument("--split", type=int, default=25, help="init states [0, split) search, [split, 50) eval")
    p.add_argument("--top_shared", type=int, default=3)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    return p.parse_args()


class TicketEpisodes:
    """Episode keys for run_episodes: key = cond * STRIDE + global init index, so the act function can read which
    condition (ticket, or -1 = base) an episode uses. The proxy env decodes keys before reset."""

    STRIDE = 10**6

    def __init__(self, venv):
        self.venv = venv
        self.n, self.max_steps = venv.n, venv.max_steps

    def key(self, cond, g):
        return (cond + 1) * self.STRIDE + g

    def cond(self, key):
        return np.asarray(key) // self.STRIDE - 1

    def reset(self, ids, keys):
        return self.venv.reset(ids, [int(k) % self.STRIDE for k in keys])

    def step_chunk(self, ids, actions):
        return self.venv.step_chunk(ids, actions)


def run(proxy, pi0, tickets, k, n_modes, items, rng):
    """items: list of (cond, task position, global init index). Returns {(cond, task pos): [successes, episodes]}."""
    basis = dct_basis(pi0.horizon, n_modes).astype(np.float32)

    def act(batch):
        cond = proxy.cond(batch["init_idx"])
        B = len(cond)
        x_T = batch["x_T"].reshape(B, pi0.horizon, -1)
        z = np.einsum("tj,btc->bjc", basis, x_T[..., :N_REAL]).reshape(B, -1)  # base: w = x_T
        ks = np.zeros(B, np.int32)
        has = cond >= 0
        z[has] = tickets[cond[has]]
        ks[has] = k
        return ks, z, None

    keys = [proxy.key(c, g) for c, _, g in items]
    task_of = {proxy.key(c, g): tp for c, tp, g in items}
    eps, _ = run_episodes(proxy, pi0, keys, act, QUERY_FREQ, rng, xt_full=True, w_layout="lowfreq", n_modes=n_modes)
    out = {}
    for e in eps:
        r = out.setdefault((int(proxy.cond(e.init_idx)), task_of[e.init_idx]), [0, 0])
        r[0] += int(e.success)
        r[1] += 1
    return out


def main():
    a = parse()
    from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv
    from adsrl_pi0.sampler import SteeredPi0

    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    rng = np.random.default_rng([a.seed, a.k])
    tk_path = os.path.join(a.out, "tickets.npy")
    if not os.path.exists(tk_path):
        np.save(tk_path, np.random.default_rng(a.seed).standard_normal((a.n_tickets, a.n_modes * N_REAL)).astype(np.float32))
    tickets = np.load(tk_path)  # the same tickets for every k (seeded by --seed only)
    pi0 = SteeredPi0.load_model("pi05")
    t0 = time.time()

    search_csv = os.path.join(a.out, "search.csv")
    if not os.path.exists(search_csv):
        venv = MultiTaskLiberoVecEnv(a.n_envs, a.search_tasks, suite=a.suite, seed=a.seed)
        proxy = TicketEpisodes(venv)
        inits = np.random.default_rng(a.seed + 1).choice(a.split, a.eps_per_task, replace=False)
        items = [(c, tp, int(venv.offsets[tp] + i)) for c in range(-1, a.n_tickets)
                 for tp in range(len(a.search_tasks)) for i in inits]
        res = run(proxy, pi0, tickets, a.k, a.n_modes, items, rng)
        venv.close()
        with open(search_csv + ".tmp", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["ticket", "task", "successes", "episodes"])
            for (c, tp), (s, n) in sorted(res.items()):
                w.writerow([c, a.search_tasks[tp], s, n])
        os.replace(search_csv + ".tmp", search_csv)
        print(f"[search] done in {time.time() - t0:.0f}s", flush=True)

    rows = list(csv.DictReader(open(search_csv)))
    score = np.zeros((a.n_tickets, len(a.search_tasks)))
    for r in rows:
        if int(r["ticket"]) >= 0:
            score[int(r["ticket"]), a.search_tasks.index(int(r["task"]))] = int(r["successes"]) / int(r["episodes"])
    base = {int(r["task"]): int(r["successes"]) / int(r["episodes"]) for r in rows if int(r["ticket"]) < 0}
    shared = list(np.argsort(-score.mean(1), kind="stable")[: a.top_shared])
    per_task = {t: int(np.argmax(score[:, j])) for j, t in enumerate(a.search_tasks)}
    print(f"[search] base {base}; best shared tickets {shared} mean {score.mean(1)[shared].round(3).tolist()}; "
          f"per-task {per_task}", flush=True)

    eval_csv = os.path.join(a.out, "eval.csv")
    if not os.path.exists(eval_csv):
        venv = MultiTaskLiberoVecEnv(a.n_envs, a.eval_tasks, suite=a.suite, seed=a.seed + 7)
        proxy = TicketEpisodes(venv)
        held = range(a.split, min(venv.n_inits))
        items = [(c, tp, int(venv.offsets[tp] + i)) for c in [-1] + shared for tp in range(len(a.eval_tasks))
                 for i in held]
        items += [(per_task[t], a.eval_tasks.index(t), int(venv.offsets[a.eval_tasks.index(t)] + i))
                  for t in a.search_tasks if t in a.eval_tasks and per_task[t] not in shared for i in held]
        res = run(proxy, pi0, tickets, a.k, a.n_modes, items, rng)
        venv.close()
        labels = {-1: "base", **{c: f"shared{r}" for r, c in enumerate(shared)}}
        with open(eval_csv + ".tmp", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["label", "ticket", "task", "successes", "episodes", "in_search"])
            for (c, tp), (s, n) in sorted(res.items()):
                t = a.eval_tasks[tp]
                lab = labels.get(c, "per_task")
                if c in shared and per_task.get(t) == c:
                    lab += "+per_task"
                w.writerow([lab, c, t, s, n, int(t in a.search_tasks)])
        os.replace(eval_csv + ".tmp", eval_csv)
        print(f"[eval] done in {time.time() - t0:.0f}s", flush=True)
    for r in csv.DictReader(open(eval_csv)):
        print(r, flush=True)


if __name__ == "__main__":
    main()
