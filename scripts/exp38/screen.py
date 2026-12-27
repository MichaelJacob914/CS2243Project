"""exp38 base screen: pi0.5 (robocasa365 pi05_pretrain_human300) on RoboCasa365 tasks, unsteered, target split.

Episode protocol as the fork's eval client (examples/robocasa/main.py): replan every REPLAN_STEPS = 5 env steps from a
fresh 50-step chunk, at most get_task_horizon(task) steps, success = the env's success flag (episode ends there). As in
exp35 (adsrl_gr00t.env), resets are seeded (episode e of a task uses seed e) and the chunk's noise is seeded per
(task, episode, chunk), so a rerun reproduces the screen. --parity first checks that the steered sampler at k = K (no
steering) equals openpi's Policy.infer on the same observation and noise.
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
from adsrl_pi0.robocasa import REPLAN_STEPS, env_actions, infer, load_pi05_robocasa, pi05_obs  # noqa: E402


def parity(pi, obs, seed=0):
    x_T = np.random.default_rng(seed).standard_normal((pi.horizon, pi.action_dim)).astype(np.float32)
    ours = infer(pi, [obs], x_T[None], pi.num_steps, x_T[None])[0]
    ref = np.asarray(pi.policy.infer(obs, noise=x_T)["actions"])
    err = float(np.abs(ours - ref).max())
    print(f"[parity] steered k=K vs Policy.infer: max |diff| {err:.2e} (actions {ours.shape})", flush=True)
    return err


def run_task(pi, task, a, writer, fh, done_eps):
    venv = RoboCasaVecEnv(a.n_envs, task, a.split)
    t0 = time.time()
    queue = [e for e in range(a.episodes) if e not in done_eps]
    live, n_done, succ = {}, 0, 0

    def start(slot):
        ep = queue.pop(0)
        obs = venv.reset([slot], [ep])[0]
        live[slot] = dict(ep=ep, obs=obs, chunk=0, steps=0)

    for s in range(min(venv.n, len(queue))):
        start(s)
    if a.parity:
        # bf16 rounding between two differently compiled programs: 3.3e-3 max (env units) on LIBERO pi0.5 (exp19
        # gate, accepted); 4.0e-3 here on the first RoboCasa smoke. A wiring error would be O(0.1-1).
        assert parity(pi, pi05_obs(live[0]["obs"])) < 1e-2
        a.parity = False
    while live:
        ids = sorted(live)
        eps = [live[s] for s in ids]
        x_T = np.stack([np.random.default_rng([a.seed, a.task_index[task], e["ep"], e["chunk"]]).standard_normal(
            (pi.horizon, pi.action_dim)) for e in eps]).astype(np.float32)
        acts = infer(pi, [pi05_obs(e["obs"]) for e in eps], x_T, pi.num_steps, x_T)
        res = venv.step_chunk(ids, [env_actions(acts[j, :REPLAN_STEPS]) for j in range(len(ids))])
        for (s, e), (obs, n, success) in zip(zip(ids, eps), res):
            e["obs"], e["steps"], e["chunk"] = obs, e["steps"] + n, e["chunk"] + 1
            if success or e["steps"] >= venv.max_steps:
                writer.writerow(dict(task=task, episode=e["ep"], success=int(success), steps=e["steps"]))
                fh.flush()
                n_done += 1
                succ += int(success)
                del live[s]
                if queue:
                    start(s)
    t_sim, n_sim = venv.sim_timing()
    venv.close()
    print(f"[screen] {task}: success {succ}/{n_done} = {succ / n_done:.2f}, {time.time() - t0:.0f}s "
          f"(sim {t_sim:.0f}s for {n_sim} steps)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=None)
    p.add_argument("--task_set", default="atomic_seen")
    p.add_argument("--split", default="target")
    p.add_argument("--episodes", type=int, default=21)
    p.add_argument("--n_envs", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--parity", type=int, default=1)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    from robocasa.utils.dataset_registry import TASK_SET_REGISTRY

    tasks = a.tasks or list(TASK_SET_REGISTRY[a.task_set])
    a.task_index = {t: i for i, t in enumerate(sorted(set(TASK_SET_REGISTRY[a.task_set]) | set(tasks)))}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "screen.csv")
    done = {}  # task -> finished episode ids (a requeued job resumes mid-task)
    if os.path.exists(path):
        for r in csv.DictReader(open(path)):
            done.setdefault(r["task"], set()).add(int(r["episode"]))
    fh = open(path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=["task", "episode", "success", "steps"])
    if fh.tell() == 0:
        writer.writeheader()
    pi = load_pi05_robocasa()
    for task in tasks:
        if len(done.get(task, ())) < a.episodes:
            run_task(pi, task, a, writer, fh, done.get(task, set()))


if __name__ == "__main__":
    main()
