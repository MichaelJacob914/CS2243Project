"""exp19 pipeline for one (suite, energy): calibrate the guidance strength of each step setting, time it, then roll
out base and every (setting, target) at matched strength.

1. Calibration (no rollouts; calib.json, reused if present): on the first chunk of --calib_states start states (tasks x
   init states 0, 1, ...; one x_T seed), bisect log10 lambda per setting until the executed-action change vs the
   unguided chunk (disp, env units) equals each --targets value; record E/E0 there (efficiency = (1 - E/E0) / disp).
2. Timing (timing.json): wall time of one sampler call (guided + unguided chunk, batch --n_envs) per setting, after
   compilation, median of --time_reps; base = no guidance (the unguided cost).
3. Rollouts (episodes.csv, pi05_guidance.run_condition): base + every (setting, target) on tasks x init states
   [--init_lo, --init_hi), saved per (condition, task); finished pairs are skipped.

    python scripts/exp19/pi05_pipeline.py --suite libero_object_temp_x0.3 --energy reach \
        --settings k0 k9 k7-9 all --out <dir>
"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp19"))

from pi05_guidance import (ENERGIES, QUERY_FREQ, Guided, Select, append_rows, energy_inputs,  # noqa: E402
                           episode_target, parse_condition, policy_obs, run_condition)


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--energy", default="reach", choices=sorted(ENERGIES))
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--prompt", default=None, help="replace every task prompt with this one (generic prompt)")
    p.add_argument("--settings", nargs="*", default=[], help="gradient guidance: k<j> | k<a>-<b> | all")
    p.add_argument("--select_ks", type=int, nargs="*", default=[], help="branch-and-select at these steps")
    p.add_argument("--select_n", type=int, nargs="*", default=[8], help="candidates per branch-and-select")
    p.add_argument("--renoise_ks", type=int, nargs="*", default=[], help="energy-free re-noise at these steps (r<k>)")
    p.add_argument("--targets", type=float, nargs="+", default=[0.15, 0.3])
    p.add_argument("--no_base", action="store_true", help="skip the base condition (run by another line)")
    p.add_argument("--calib_states", type=int, default=10, help="also the number of parallel envs if > --n_envs")
    p.add_argument("--bisect_iters", type=int, default=9)
    p.add_argument("--time_reps", type=int, default=5)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--full_jacobian", type=int, default=1)
    p.add_argument("--init_lo", type=int, default=0)
    p.add_argument("--init_hi", type=int, default=15)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_chunks", type=int, default=None)
    p.add_argument("--out", required=True)
    return p.parse_args()


def first_chunk_inputs(venv, tasks, n_states, num_envs_per_task, energy, seed):
    """Observations of the first chunk on n_states start states spread over the tasks (init states 0, 1, ...)."""
    picks = [(j, i) for i in range(num_envs_per_task) for j in range(len(tasks))][:n_states]
    gs = [int(venv.offsets[j] + i) for j, i in picks]
    obs = venv.reset(list(range(len(picks))), gs)
    eps = [dict(obs=o, obj=episode_target(o, energy, seed, tasks[j], g), lifted=False)
           for o, (j, _), g in zip(obs, picks, gs)]
    return obs, eps


def calibrate(guided, obs, eps, a, num_steps):
    rng = np.random.default_rng(0)
    x_T = rng.standard_normal((len(obs), guided.pi0.horizon, guided.pi0.action_dim)).astype(np.float32)
    eef = np.stack([o["state"][:3] for o in obs]).astype(np.float32)
    target, weight, active = energy_inputs(a.energy, eps)
    active = np.ones_like(active)  # first chunk: every energy is on

    def probe(setting, lam):
        a_g, a_u, e_g, e_u, _ = guided([policy_obs(o, a.prompt) for o in obs], x_T,
                                       *parse_condition(f"{setting}:{lam}", num_steps), a.alpha, eef, target, active,
                                       weight)
        disp = float(np.linalg.norm(a_g[:, :QUERY_FREQ] - a_u[:, :QUERY_FREQ], axis=-1).mean())
        return disp, float(np.mean(e_g) / np.mean(e_u))

    res = {}
    for setting in a.settings:
        res[setting] = {}
        for t in a.targets:
            lo, hi = 0.0, 7.0  # log10 lambda
            for _ in range(a.bisect_iters):
                mid = (lo + hi) / 2
                disp, ratio = probe(setting, 10**mid)
                lo, hi = (mid, hi) if disp < t else (lo, mid)
            lam = float(f"{10**mid:.3g}")
            res[setting][str(t)] = dict(lam=lam, disp=disp, energy_ratio=ratio, efficiency=(1 - ratio) / disp)
            print(f"[calib {setting} target {t}] lambda {lam:g} disp {disp:.3f} E/E0 {ratio:.3f}", flush=True)
    return res


def timing(guided, obs, eps, a, num_steps):
    obs, eps = obs[: a.n_envs], eps[: a.n_envs]
    x_T = np.random.default_rng(1).standard_normal((len(obs), guided.pi0.horizon, guided.pi0.action_dim)).astype(
        np.float32)
    eef = np.stack([o["state"][:3] for o in obs]).astype(np.float32)
    target, weight, active = energy_inputs(a.energy, eps)
    res = {}
    for setting in ["base"] + a.settings:
        cond = "base" if setting == "base" else f"{setting}:100"
        args = ([policy_obs(o, a.prompt) for o in obs], x_T, *parse_condition(cond, num_steps), a.alpha, eef, target,
                np.ones_like(active), weight)
        guided(*args)  # compile / warm up
        ts = []
        for _ in range(a.time_reps):
            t0 = time.time()
            guided(*args)
            ts.append(time.time() - t0)
        res[setting] = float(np.median(ts))
        print(f"[timing {setting}] {res[setting]:.3f} s per call (batch {len(obs)})", flush=True)
    return res


def main():
    a = parse()
    from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv
    from adsrl_pi0.sampler import SteeredPi0

    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    pi0 = SteeredPi0.load_model("pi0")
    guided = Guided(pi0, a.full_jacobian)
    n_per_task = -(-a.calib_states // len(a.tasks))
    venv = MultiTaskLiberoVecEnv(max(a.n_envs, a.calib_states), a.tasks, suite=a.suite, seed=a.seed,
                                 with_objects=True, cache_one=True)
    calib_path, time_path = os.path.join(a.out, "calib.json"), os.path.join(a.out, "timing.json")
    if not (os.path.exists(calib_path) and os.path.exists(time_path)):
        obs, eps = first_chunk_inputs(venv, a.tasks, a.calib_states, n_per_task, a.energy, a.seed)
        if not os.path.exists(calib_path):
            json.dump(calibrate(guided, obs, eps, a, pi0.num_steps), open(calib_path, "w"), indent=1)
        if not os.path.exists(time_path):
            json.dump(timing(guided, obs, eps, a, pi0.num_steps), open(time_path, "w"), indent=1)
    calib = json.load(open(calib_path))
    conds = (([] if a.no_base else ["base"]) + [f"b{k}:{n}" for n in a.select_n for k in a.select_ks]
             + [f"r{k}" for k in a.renoise_ks] + [f"{s}:{calib[s][str(t)]['lam']:g}" for t in a.targets
                                                   for s in a.settings])
    select = Select(pi0)

    path = os.path.join(a.out, "episodes.csv")
    done = {(r["condition"], int(r["task"])) for r in csv.DictReader(open(path))} if os.path.exists(path) else set()
    t0 = time.time()
    for j, task in enumerate(a.tasks):  # task-major: one simulator per worker stays valid for all conditions
        for cond in conds:
            if (cond, task) in done:
                continue
            items = [(task, int(venv.offsets[j] + i)) for i in range(a.init_lo, a.init_hi)]
            rows = run_condition(venv, guided, cond, items, a, select)
            append_rows(path, rows)
        print(f"[task {task}] done ({time.time() - t0:.0f}s this start)", flush=True)
    for cond in conds:
        rows = [r for r in csv.DictReader(open(path)) if r["condition"] == cond]
        m = lambda key: np.nanmean([float(r[key]) for r in rows])  # noqa: E731
        print(f"[{cond}] success {m('success'):.3f} disp {m('disp'):.4f} energy {m('energy_guided'):.4f} vs unguided "
              f"{m('energy_unguided'):.4f} ({len(rows)} eps)", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
