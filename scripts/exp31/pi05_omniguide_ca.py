"""Option B: OmniGuide Collision Avoidance (-log SDF repeller, Song et al. CoRL 2026 Eq. 8)
on frozen pi0.5 + LIBERO-object across steering steps (base, t=0, t=5, t=9, all).

Places a virtual 3D obstacle sphere (radius R_OBS=0.055 m, barrier D_BAR=0.14 m) directly along
the initial approach line between the robot's initial end-effector and the target object, and
evaluates BOTH Safety Rate (% collision-free episodes) AND Original LIBERO Task Success Rate.
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "exp19"))

from adsrl_pi0.guidance import POS_SCALE, unnormalize_fn
from adsrl_pi0.sampler import NUM_STEPS, SteeredPi0, _velocity, module_jit_fn
from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv
from pi05_guidance import QUERY_FREQ, parse_condition

R_OBS = 0.055   # m: virtual obstacle radius
D_BAR = 0.14    # m: OmniGuide barrier distance d (Eq. 8)


def ca_repulsive_energy(a_model, unnorm, eef, obs_center, active, n_exec: int, pos_scale: float = POS_SCALE):
    """OmniGuide Eq. 8 repulsive energy: -log(SDF(X)/d) for 0 < SDF(X) <= d, 0 outside."""
    a = jnp.clip(unnorm(a_model[:, :n_exec, :3]), -1.0, 1.0)
    X = eef[:, None, :] + pos_scale * jnp.cumsum(a, axis=1)  # (B, n_exec, 3)
    dist = jnp.sqrt(jnp.sum((X - obs_center[:, None, :]) ** 2, axis=-1) + 1e-8)
    sdf = dist - R_OBS
    sdf_clamped = jnp.clip(sdf, 1e-3, D_BAR)
    e = jnp.where(sdf < D_BAR, -jnp.log(sdf_clamped / D_BAR), 0.0)
    return jnp.sum(e, axis=1) * active


def guided_ca_sample_actions(model, observation, x_T, guide_mask, lam, alpha, eef, obs_center, active, unnorm,
                             n_exec: int, num_steps: int = NUM_STEPS, full_jacobian: bool = True):
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    observation = _model.preprocess_observation(None, observation, train=False)
    dt = -1.0 / num_steps
    x_T = jnp.asarray(x_T, jnp.float32)
    prefix_tokens, prefix_mask, prefix_ar_mask = model.embed_prefix(observation)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = model.PaliGemma.llm([prefix_tokens, None], mask=make_attn_mask(prefix_mask, prefix_ar_mask),
                                      positions=positions)

    def velocity(x_t, time):
        return _velocity(model, observation, prefix_mask, kv_cache, x_t, time)

    def energy_sum(a_hat):
        return jnp.sum(ca_repulsive_energy(a_hat, unnorm, eef, obs_center, active, n_exec))

    def guidance(x_t, time, v_t):
        if full_jacobian:
            g = jax.grad(lambda x: energy_sum(x - time * velocity(x, time)))(x_t)
        else:
            g = jax.grad(energy_sum)(x_t - time * v_t)
        norm = jnp.sqrt(jnp.sum(g**2, axis=(1, 2), keepdims=True))
        return g * jnp.minimum(1.0, alpha / jnp.maximum(norm, 1e-12))

    def step(j, carry):
        x_g, x_u, time, applied = carry
        v_g = velocity(x_g, time)
        push = jax.lax.cond(guide_mask[j], lambda: guidance(x_g, time, v_g), lambda: jnp.zeros_like(x_g))
        x_g = x_g + dt * v_g - abs(dt) * lam * push
        x_u = x_u + dt * velocity(x_u, time)
        return x_g, x_u, time + dt, applied + abs(dt) * lam * jnp.sqrt(jnp.sum(push**2, axis=(1, 2)))

    applied0 = jnp.zeros(x_T.shape[0], jnp.float32)
    x_g, x_u, _, applied = jax.lax.fori_loop(0, num_steps, step, (x_T, x_T, jnp.float32(1.0), applied0))
    e = lambda a: ca_repulsive_energy(a, unnorm, eef, obs_center, jnp.ones_like(active), n_exec)  # noqa: E731
    return x_g, x_u, e(x_g), e(x_u), applied


class GuidedCA:
    def __init__(self, pi0, full_jacobian=True):
        import openpi.transforms as T
        un = [t for t in pi0.policy._output_transform.transforms if isinstance(t, T.Unnormalize)]
        assert len(un) == 1
        fn = functools.partial(guided_ca_sample_actions, unnorm=unnormalize_fn(un[0].norm_stats, un[0].use_quantiles))
        self.pi0 = pi0
        self.fn = module_jit_fn(fn, pi0.model, static_argnames=("n_exec", "num_steps", "full_jacobian"))
        self.full_jacobian = bool(full_jacobian)

    def __call__(self, obs_list, x_T, mask, lam, alpha, eef, obs_center, active):
        b = len(obs_list)
        bp = (1 << (b - 1).bit_length()) if b <= 4 else -(-b // 4) * 4
        pad = lambda x: np.concatenate([x, np.repeat(x[:1], bp - b, axis=0)]) if bp > b else x  # noqa: E731
        observation, state = self.pi0.prepare(list(obs_list) + [obs_list[0]] * (bp - b))
        out = self.fn(observation, pad(x_T), mask, np.float32(lam), np.float32(alpha), pad(eef), pad(obs_center),
                      pad(active), n_exec=QUERY_FREQ, num_steps=self.pi0.num_steps, full_jacobian=self.full_jacobian)
        a_g, a_u, e_g, e_u, applied = (np.asarray(o)[:b] for o in out)
        env = lambda a: np.asarray(  # noqa: E731
            self.pi0.policy._output_transform({"state": np.asarray(state)[:b], "actions": a})["actions"])
        return env(a_g), env(a_u), e_g, e_u, applied


def make_obstacle(obs):
    """Place virtual sphere right on the approach path between initial EEF and target object."""
    eef0 = obs["state"][:3].astype(np.float32)
    obj0 = obs["objects"][obs["interest"][0]].astype(np.float32)
    # 50% of the way from EEF to target object, +0.02m in z so arm passes straight through it
    return (0.50 * eef0 + 0.50 * obj0 + np.array([0.0, 0.0, 0.02], dtype=np.float32)).astype(np.float32)


def calibrate(guided, venv, tasks, settings, target_disp, alpha, num_steps):
    picks = [(j, 0) for j in range(min(8, len(tasks)))]
    gs = [int(venv.offsets[j] + i) for j, i in picks]
    obs = venv.reset(list(range(len(picks))), gs)
    rng = np.random.default_rng(0)
    x_T = rng.standard_normal((len(obs), guided.pi0.horizon, guided.pi0.action_dim)).astype(np.float32)
    eef = np.stack([o["state"][:3] for o in obs]).astype(np.float32)
    # Place test obstacle right next to eef (0.09m ahead) so SDF < D_BAR during calibration
    obs_c = np.stack([o["state"][:3] + np.array([0.06, 0.0, -0.06], dtype=np.float32) for o in obs]).astype(np.float32)
    active = np.ones(len(obs), dtype=np.float32)

    calib = {}
    for s in settings:
        lo, hi = -1.0, 5.0
        best_lam, best_d = 10.0, 0.0
        for _ in range(9):
            mid = 0.5 * (lo + hi)
            lam = 10.0 ** mid
            mask, _ = parse_condition(f"{s}:{lam}", num_steps)
            a_g, a_u, _, _, _ = guided([o["pi0"] for o in obs], x_T, mask, lam, alpha, eef, obs_c, active)
            disp = float(np.linalg.norm(a_g[:, :QUERY_FREQ] - a_u[:, :QUERY_FREQ], axis=-1).mean())
            best_lam, best_d = lam, disp
            if disp < target_disp:
                lo = mid
            else:
                hi = mid
        calib[s] = {"lam": float(best_lam), "disp": float(best_d)}
        print(f"[calib {s}] target={target_disp} -> lam={best_lam:.2f} (disp={best_d:.4f})", flush=True)
    return calib


def run_condition(venv, guided, cond, items, alpha, seed):
    mask, lam = parse_condition(cond, guided.pi0.num_steps)
    queue = list(items)
    live = {}
    rows = []

    def start(i):
        task, g = queue.pop(0)
        obs = venv.reset([i], [g])[0]
        obs_c = make_obstacle(obs)
        live[i] = dict(task=task, g=g, obs=obs, obs_c=obs_c, steps=0, min_sdf=999.0, collided=False,
                       disp=[], active_chunks=0)

    for i in range(min(len(venv.remotes), len(queue))):
        start(i)

    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        x_T = np.stack([
            np.random.default_rng([seed, e["task"], e["g"], e["steps"]]).standard_normal(
                (guided.pi0.horizon, guided.pi0.action_dim)).astype(np.float32)
            for e in eps
        ])
        eef = np.stack([e["obs"]["state"][:3] for e in eps]).astype(np.float32)
        obs_c = np.stack([e["obs_c"] for e in eps]).astype(np.float32)
        active = np.ones(len(eps), dtype=np.float32)

        if lam == 0.0:
            a_g = guided.pi0.infer([e["obs"]["pi0"] for e in eps], x_T, np.zeros(len(eps), np.int32), x_T)
            a_u = a_g
        else:
            a_g, a_u, _, _, _ = guided([e["obs"]["pi0"] for e in eps], x_T, mask, lam, alpha, eef, obs_c, active)

        disps = np.linalg.norm(a_g[:, :QUERY_FREQ] - a_u[:, :QUERY_FREQ], axis=-1).mean(axis=-1)
        results = venv.step_chunk(ids, [a_g[j, :QUERY_FREQ] for j in range(len(ids))])
        for idx_i, i in enumerate(ids):
            obs_n, n_st, success = results[idx_i]
            e = live[i]
            e["obs"] = obs_n
            e["steps"] += n_st
            e["disp"].append(float(disps[idx_i]))
            eef_now = e["obs"]["state"][:3]
            sdf_now = float(np.linalg.norm(eef_now - e["obs_c"]) - R_OBS)
            e["min_sdf"] = min(e["min_sdf"], sdf_now)
            if sdf_now <= 0.0:
                e["collided"] = True
            if success or e["steps"] >= venv.max_steps:
                succ = int(bool(success))
                safe = int(not e["collided"])
                rows.append(dict(
                    condition=cond, task=e["task"], init=e["g"] - venv.offsets[venv.task_index(e["g"])],
                    success=succ, safe=safe, safe_and_success=int(safe and succ),
                    min_sdf=round(e["min_sdf"], 4), steps=e["steps"],
                    disp=round(float(np.mean(e["disp"])), 4),
                ))
                del live[i]
                if queue:
                    start(i)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--init_lo", type=int, default=0)
    p.add_argument("--init_hi", type=int, default=10)
    p.add_argument("--settings", nargs="+", default=["k0", "k5", "k9", "all"])
    p.add_argument("--target_disp", type=float, default=0.25)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    os.makedirs(a.out, exist_ok=True)
    pi0 = SteeredPi0.load_model("pi05")
    guided = GuidedCA(pi0, full_jacobian=True)
    venv = MultiTaskLiberoVecEnv(a.n_envs, a.tasks, suite=a.suite, seed=a.seed, with_objects=True, cache_one=True)

    calib_path = os.path.join(a.out, "calib.json")
    if os.path.exists(calib_path):
        calib = json.load(open(calib_path))
    else:
        calib = calibrate(guided, venv, a.tasks, a.settings, a.target_disp, a.alpha, pi0.num_steps)
        json.dump(calib, open(calib_path, "w"), indent=1)

    conds = ["base"] + [f"{s}:{calib[s]['lam']:g}" for s in a.settings]
    csv_path = os.path.join(a.out, "episodes.csv")
    fields = ["condition", "task", "init", "success", "safe", "safe_and_success", "min_sdf", "steps", "disp"]
    done = set()
    if os.path.exists(csv_path):
        for r in csv.DictReader(open(csv_path)):
            done.add((r["condition"], int(r["task"])))
    else:
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    t0 = time.time()
    for j, task in enumerate(a.tasks):
        for cond in conds:
            if (cond, task) in done:
                continue
            items = [(task, int(venv.offsets[j] + i)) for i in range(a.init_lo, a.init_hi)]
            rows = run_condition(venv, guided, cond, items, a.alpha, a.seed)
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerows(rows)
        print(f"[task {task}] done ({time.time() - t0:.0f}s)", flush=True)

    all_rows = list(csv.DictReader(open(csv_path)))
    for cond in conds:
        sub = [r for r in all_rows if r["condition"] == cond]
        n = len(sub)
        if n == 0:
            continue
        succ = np.mean([int(r["success"]) for r in sub]) * 100
        safe = np.mean([int(r["safe"]) for r in sub]) * 100
        both = np.mean([int(r["safe_and_success"]) for r in sub]) * 100
        disp = np.mean([float(r["disp"]) for r in sub])
        print(f"[{cond:14s}] n={n:3d}  safe={safe:5.1f}%  task_succ={succ:5.1f}%  safe&succ={both:5.1f}%  disp={disp:.4f}", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
