"""exp20: test-time gradient guidance of robomimic DPPO policies at single denoising steps, step ranges and every step,
at matched strength (the robomimic counterpart of scripts/exp19/pi05_pipeline.py). Runs on CPU (the MLPs are small).

1. Calibration (calib.json, reused): on the first chunk of --calib_states seeded start states, bisect log10 lambda per
   setting until the executed-action change vs the unguided chunk from the same x_T (disp: mean L2 over the chunk's
   actions, env units) equals each --targets value; record E/E0 (efficiency = (1 - E/E0) / disp).
2. Timing (timing.json): one sampler call (guided + unguided chunk) per setting at the rollout batch size.
3. Rollouts (episodes.csv): base + every (setting, target); episode e starts from reset seed --seed0 + e and x_T of
   chunk c is drawn from seed (--seed, e, c), so every condition sees the same init states and noise. Saved per
   condition; finished conditions are skipped.

Energy: adsrl/guidance.py attractor per arm (adsrl/guidance_env.py GUIDE_TASKS) with the gate-fitted position scale
(<gate dir>/gate_<task>.json), each arm's attractor on until its target object is lifted LIFT m.
Settings: "k<j>" one step, "k<a>-<b>" steps a..b (DPPO order: 0 = noisiest), "all".
    python scripts/exp19/robomimic_guidance.py --task can --settings k0 k7 all --out <dir>"""

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp15"))
import paths  # noqa: E402, F401
from tasks import load_policy  # noqa: E402

from adsrl.guidance import attractor_energy, guided_ddim_sample, unnormalize_fn  # noqa: E402
from adsrl.guidance_env import GUIDE_TASKS, LIFT, GuideVecEnv, normalization  # noqa: E402


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=sorted(GUIDE_TASKS))
    p.add_argument("--settings", nargs="+", required=True)
    p.add_argument("--targets", type=float, nargs="+", default=[0.05, 0.15, 0.4])
    p.add_argument("--no_base", action="store_true")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--n_envs", type=int, default=24)
    p.add_argument("--calib_states", type=int, default=32)
    p.add_argument("--bisect_iters", type=int, default=12)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seed0", type=int, default=1000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--calib_from", help="reuse calib.json from this run dir (replicate seeds at the same lambdas)")
    p.add_argument("--gate", required=True, help="gate dir with gate_<task>.json (pos_scale)")
    p.add_argument("--out", required=True)
    return p.parse_args()


def mask_of(setting, K):
    m = np.zeros(K, bool)
    if setting == "all":
        m[:] = True
    elif setting != "base":
        lo, _, hi = setting[1:].partition("-")
        m[int(lo): int(hi or lo) + 1] = True
    return m


class Guide:
    def __init__(self, a):
        self.spec = GUIDE_TASKS[a.task]
        self.K, self.H = self.spec["K"], self.spec["H"]
        self.model = load_policy(self.spec["policy"], self.K, "cpu")[0].eval()
        nz = normalization(self.spec["env"])
        self.unnorm = unnormalize_fn(nz["action_min"], nz["action_max"])
        self.pos_scale = json.load(open(os.path.join(a.gate, f"gate_{a.task}.json")))["pos_scale"]
        self.dims = [d for _, _, d in self.spec["arms"]]
        self.alpha = a.alpha

    def x_T(self, seed, eps, chunks):
        return torch.tensor(np.stack([np.random.default_rng([seed, e, c]).standard_normal((self.H, self.model.action_dim))
                                      for e, c in zip(eps, chunks)]), dtype=torch.float32)

    def __call__(self, obs, pos, active, x_T, setting, lam):
        eef = torch.tensor(np.stack([[p[e] for e, _, _ in self.spec["arms"]] for p in pos]))
        tgt = torch.tensor(np.stack([[p[t] for _, t, _ in self.spec["arms"]] for p in pos]))
        act = torch.tensor(np.asarray(active, np.float32))
        E = lambda a: attractor_energy(a, self.unnorm, eef, tgt, act, self.dims, self.pos_scale)  # noqa: E731
        Eall = lambda a: attractor_energy(a, self.unnorm, eef, tgt, torch.ones_like(act), self.dims,  # noqa: E731
                                          self.pos_scale)
        a_g, a_u, applied = guided_ddim_sample(self.model, {"state": torch.tensor(np.stack(obs))}, x_T,
                                               mask_of(setting, self.K), lam, self.alpha, E)
        disp = (self.unnorm(a_g) - self.unnorm(a_u)).norm(dim=-1).mean(dim=1)
        with torch.no_grad():
            return a_g.numpy(), disp.numpy(), Eall(a_g).numpy(), Eall(a_u).numpy(), applied.numpy()


def calibrate(g, venv, a):
    ids = list(range(min(a.calib_states, venv.n)))
    res0 = venv.reset(ids, [a.seed0 - 1 - i for i in ids])  # calibration states, not in the rollout seeds
    obs, pos = [r[0] for r in res0], [r[1] for r in res0]
    act = np.ones((len(ids), len(g.spec["arms"])), np.float32)
    x_T = g.x_T(a.seed + 7, ids, [0] * len(ids))
    out = {}
    for s in a.settings:
        out[s] = {}
        for t in a.targets:
            lo, hi = -2.0, 7.0
            for _ in range(a.bisect_iters):
                mid = (lo + hi) / 2
                _, disp, eg, eu, _ = g(obs, pos, act, x_T, s, 10**mid)
                lo, hi = (mid, hi) if disp.mean() < t else (lo, mid)
            ratio = float(eg.mean() / eu.mean())
            out[s][str(t)] = dict(lam=float(f"{10**mid:.3g}"), disp=float(disp.mean()), energy_ratio=ratio,
                                  efficiency=(1 - ratio) / max(float(disp.mean()), 1e-9))
            print(f"[calib {s} {t}] lambda {10**mid:.3g} disp {disp.mean():.3f} E/E0 {ratio:.3f}", flush=True)
    return out


def timing(g, venv, a):
    ids = list(range(venv.n))
    res0 = venv.reset(ids, [a.seed0 - 1 - i for i in ids])
    obs, pos = [r[0] for r in res0], [r[1] for r in res0]
    act = np.ones((len(ids), len(g.spec["arms"])), np.float32)
    x_T = g.x_T(a.seed + 9, ids, [0] * len(ids))
    out = {}
    for s in ["base"] + a.settings:
        g(obs, pos, act, x_T, s, 1.0)
        ts = []
        for _ in range(5):
            t0 = time.time()
            g(obs, pos, act, x_T, s, 1.0)
            ts.append(time.time() - t0)
        out[s] = float(np.median(ts))
        print(f"[timing {s}] {out[s] * 1e3:.1f} ms per call (batch {len(ids)})", flush=True)
    return out


def run_condition(g, venv, setting, lam, a):
    queue, live, rows = list(range(a.episodes)), {}, []
    max_steps = g.spec["max_steps"]
    n_arms = len(g.spec["arms"])

    def start(i):
        e = queue.pop(0)
        obs, pos = venv.reset([i], [a.seed0 + e])[0]
        z0 = [pos[t][2] for _, t, _ in g.spec["arms"]]
        live[i] = dict(e=e, obs=obs, pos=pos, z0=z0, lifted=[False] * n_arms, steps=0, chunk=0, disp=[], eg=[], eu=[],
                       applied=[], active_chunks=0, sample_s=[])

    for i in range(min(venv.n, len(queue))):
        start(i)
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        act = np.array([[0.0 if l else 1.0 for l in ep["lifted"]] for ep in eps], np.float32)
        x_T = g.x_T(a.seed, [ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        t0 = time.time()
        a_g, disp, eg, eu, applied = g([ep["obs"] for ep in eps], [ep["pos"] for ep in eps], act, x_T, setting, lam)
        call_s = time.time() - t0
        res = venv.step_chunk(ids, list(a_g))
        for j, (i, ep) in enumerate(zip(ids, eps)):
            obs, pos, n, success = res[j]
            ep["disp"].append(float(disp[j]))
            ep["sample_s"].append(call_s)
            if act[j].any():
                ep["active_chunks"] += 1
                ep["eg"].append(float(eg[j]))
                ep["eu"].append(float(eu[j]))
                ep["applied"].append(float(applied[j]))
            ep["obs"], ep["pos"], ep["steps"], ep["chunk"] = obs, pos, ep["steps"] + n, ep["chunk"] + 1
            for r, (_, t, _) in enumerate(g.spec["arms"]):
                ep["lifted"][r] = ep["lifted"][r] or float(pos[t][2]) > ep["z0"][r] + LIFT
            if success or ep["steps"] >= max_steps:
                m = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
                rows.append(dict(condition=f"{setting}:{lam:g}" if setting != "base" else "base", episode=ep["e"],
                                 success=int(success), steps=ep["steps"], lifted=int(all(ep["lifted"])),
                                 lifted_any=int(any(ep["lifted"])), active_chunks=ep["active_chunks"],
                                 disp=m(ep["disp"]), applied=m(ep["applied"]), energy_guided=m(ep["eg"]),
                                 energy_unguided=m(ep["eu"]), sample_s=m(ep["sample_s"])))
                del live[i]
                if queue:
                    start(i)
    return rows


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    g = Guide(a)
    venv = GuideVecEnv(a.task, a.n_envs)
    cp, tp = os.path.join(a.out, "calib.json"), os.path.join(a.out, "timing.json")
    if a.calib_from and not os.path.exists(cp):
        json.dump(json.load(open(os.path.join(a.calib_from, "calib.json"))), open(cp, "w"), indent=1)
    if not os.path.exists(cp):
        json.dump(calibrate(g, venv, a), open(cp, "w"), indent=1)
    if not os.path.exists(tp):
        json.dump(timing(g, venv, a), open(tp, "w"), indent=1)
    calib = json.load(open(cp))
    conds = ([] if a.no_base else [("base", 0.0)]) + [(s, calib[s][str(t)]["lam"]) for t in a.targets
                                                      for s in a.settings]
    path = os.path.join(a.out, "episodes.csv")
    done = {r["condition"] for r in csv.DictReader(open(path))} if os.path.exists(path) else set()
    for s, lam in conds:
        name = "base" if s == "base" else f"{s}:{lam:g}"
        if name in done:
            continue
        t0 = time.time()
        rows = run_condition(g, venv, s, lam, a)
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        m = lambda k: np.nanmean([r[k] for r in rows])  # noqa: E731
        print(f"[{name}] success {m('success'):.3f} lifted {m('lifted'):.3f} disp {m('disp'):.4f} "
              f"E/E0 {m('energy_guided') / m('energy_unguided'):.3f} ({len(rows)} eps, {time.time() - t0:.0f}s)",
              flush=True)
    venv.close()


if __name__ == "__main__":
    main()
