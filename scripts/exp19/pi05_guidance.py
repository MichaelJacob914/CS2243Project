"""exp19: OmniGuide-style test-time gradient guidance of pi0.5 at ONE flow step k (or at every step), LIBERO(-PRO).

Guidance (adsrl_pi0/guidance.py): an end-effector attractor; --energy picks its target, axes and when it is on
(ENERGIES below; "reach", the default, pulls to the ground-truth position of the task's first object of interest, the
object to pick, until it is lifted 3 cm above its starting height). Each condition = (steps, lambda): steps "k<j>"
guides flow step j only, "k<a>-<b>" steps a..b, "all" every step, "base" none. For every
chunk the unguided chunk from the same x_T is also sampled, to record how far guidance moved the executed actions
(strength is compared at equal action change, not only equal lambda).

Episodes: every task in --tasks x init states [--init_lo, --init_hi), one episode each, per condition; x_T is seeded
by (seed, task, init state, chunk index), so all conditions start from the same noise. Rows are appended to
episodes.csv after each (condition, task); finished pairs are skipped (requeue-safe at that granularity).

    python scripts/exp19/pi05_guidance.py --suite libero_object_temp_x0.3 --tasks 0 1 2 5 6 9 \
        --conditions base k0:4 k5:4 all:4 --out <dir>
"""

import argparse
import csv
import functools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

QUERY_FREQ = 10  # exp12 recipe: pi0.5 chunk of 10, all executed
LIFT = 0.03  # m above the object's starting height at which the object counts as lifted
GATE = 0.06  # m: "gated" switches the reach attractor off within this distance of the object
HOVER = 0.08  # m: "hover" target height above the object
HOVER_XY = 0.03  # m: "hover" switches off once the end effector is this close to the object horizontally
PLACE_Z = 0.10  # m: "place" target height above the basket after the lift
ENERGIES = {
    "reach": "attractor to the object until lifted",
    "xy": "reach on the horizontal axes only",
    "gated": f"reach, off within {GATE} m of the object",
    "hover": f"attractor to {HOVER} m above the object until within {HOVER_XY} m horizontally or lifted",
    "place": f"reach until lifted, then attractor to {PLACE_Z} m above the basket",
    "redirect": "reach to a NON-instructed object (seeded per episode) until it is lifted; the episode ends then",
}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--suite", required=True)
    p.add_argument("--tasks", type=int, nargs="+", required=True)
    p.add_argument("--prompt", default=None, help="replace every task prompt with this one")
    p.add_argument("--conditions", nargs="+", required=True,
                   help="base | k<j>:<lambda> | k<a>-<b>:<lambda> | all:<lambda>")
    p.add_argument("--energy", default="reach", choices=sorted(ENERGIES))
    p.add_argument("--alpha", type=float, default=1.0, help="per-sample L2 clip of the energy gradient")
    p.add_argument("--full_jacobian", type=int, default=1)
    p.add_argument("--init_lo", type=int, default=0)
    p.add_argument("--init_hi", type=int, default=25)
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_chunks", type=int, default=None, help="cap chunks per episode (smoke tests)")
    p.add_argument("--out", required=True)
    return p.parse_args()


def parse_condition(c, num_steps):
    """'base' -> (mask of zeros, 0); 'k3:4' -> (step 3 only, 4.0); 'k7-9:4' -> (steps 7, 8, 9, 4.0);
    'all:4' -> (every step, 4.0)."""
    if c == "base":
        return np.zeros(num_steps, bool), 0.0
    steps, lam = c.split(":")
    if steps == "all":
        return np.ones(num_steps, bool), float(lam)
    lo, _, hi = steps[1:].partition("-")
    mask = np.zeros(num_steps, bool)
    mask[int(lo): int(hi or lo) + 1] = True
    return mask, float(lam)


def energy_inputs(energy, eps):
    """(target (B, 3), axis weight (B, 3), active (B,)) of the attractor for live episodes `eps` (dicts with obs,
    obj, lifted)."""
    target, weight, active = [], [], []
    for e in eps:
        eef, objs = e["obs"]["state"][:3], e["obs"]["objects"]
        obj = objs[e["obj"]]
        w, on, tgt = np.ones(3), not e["lifted"], obj
        if energy == "xy":  # "redirect" is reach with e["obj"] = the redirect object
            w = np.array([1.0, 1.0, 0.0])
        elif energy == "gated":
            on = on and np.linalg.norm(eef - obj) > GATE
        elif energy == "hover":
            tgt = obj + np.array([0.0, 0.0, HOVER])
            on = on and np.linalg.norm(eef[:2] - obj[:2]) > HOVER_XY
        elif energy == "place" and e["lifted"]:
            tgt, on = objs[e["obs"]["interest"][1]] + np.array([0.0, 0.0, PLACE_Z]), True
        target.append(tgt)
        weight.append(w)
        active.append(float(on))
    return (np.stack(target).astype(np.float32), np.stack(weight).astype(np.float32),
            np.array(active, np.float32))


class Guided:
    """Batched guided sampling for one condition; pads the batch like SteeredPi0.sample_normalized."""

    def __init__(self, pi0, full_jacobian):
        from adsrl_pi0.guidance import guided_sample_actions, unnormalize_fn
        from adsrl_pi0.sampler import module_jit_fn
        import openpi.transforms as T

        un = [t for t in pi0.policy._output_transform.transforms if isinstance(t, T.Unnormalize)]
        assert len(un) == 1, un
        fn = functools.partial(guided_sample_actions, unnorm=unnormalize_fn(un[0].norm_stats, un[0].use_quantiles))
        self.pi0 = pi0
        self.fn = module_jit_fn(fn, pi0.model, static_argnames=("n_exec", "num_steps", "full_jacobian"))
        self.full_jacobian = bool(full_jacobian)

    def __call__(self, obs_list, x_T, mask, lam, alpha, eef, target, active, weight=None):
        b = len(obs_list)
        bp = (1 << (b - 1).bit_length()) if b <= 4 else -(-b // 4) * 4
        pad = lambda x: np.concatenate([x, np.repeat(x[:1], bp - b, axis=0)]) if bp > b else x  # noqa: E731
        if weight is None:
            weight = np.ones_like(target)
        observation, state = self.pi0.prepare(list(obs_list) + [obs_list[0]] * (bp - b))
        out = self.fn(observation, pad(x_T), mask, np.float32(lam), np.float32(alpha), pad(eef), pad(target),
                      pad(active), pad(weight), n_exec=QUERY_FREQ, num_steps=self.pi0.num_steps,
                      full_jacobian=self.full_jacobian)
        a_g, a_u, e_g, e_u, applied = (np.asarray(o)[:b] for o in out)
        env = lambda a: np.asarray(  # noqa: E731
            self.pi0.policy._output_transform({"state": np.asarray(state)[:b], "actions": a})["actions"])
        return env(a_g), env(a_u), e_g, e_u, applied


def policy_obs(obs, prompt=None):
    """The pi0.5 input of an env observation, with the task prompt replaced by `prompt` when given (exp21: a generic
    prompt that leaves the choice of object to the policy's noise)."""
    return obs["pi0"] if prompt is None else dict(obs["pi0"], prompt=prompt)


def episode_target(obs, energy, seed, task, g):
    """Object the attractor pulls to: the instructed object, or for "redirect" a non-instructed, non-basket object
    drawn with a seed fixed by (seed, task, init index)."""
    instr = obs["interest"][0]
    if energy != "redirect":
        return instr
    others = sorted(o for o in obs["objects"]  # skip the "<obj>_to_robot0_eef" relative vectors
                    if o != instr and "basket" not in o and not o.endswith("_to_robot0_eef"))
    return others[np.random.default_rng([seed, task, g, 7]).integers(len(others))]


def append_rows(path, rows):
    """Append episode rows to a csv; an existing file keeps its header (columns added later are dropped there)."""
    if os.path.exists(path):
        with open(path, newline="") as f:
            fields = next(csv.reader(f))
    else:
        fields = list(rows[0])
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if f.tell() == 0:
            w.writeheader()
        w.writerows(rows)


class Select:
    """Branch-and-select (no gradients): candidate 0 is the unsteered chunk from x_T; candidates 1..n-1 re-noise the
    flow at step k with fresh noise (SteeredPi0's steering at k, i.e. branches of the same denoising path; k = 0
    draws fresh x_T, plain best-of-n). Each candidate's executed chunk is scored with the attractor energy; the
    lowest is executed (the unsteered one where the energy is off). With force=True candidate 1 is always executed:
    the energy-free re-noising at k ("r<k>"), which measures how much the outcome is still open at step k."""

    def __init__(self, pi0):
        from adsrl_pi0.guidance import POS_SCALE

        self.pi0, self.pos_scale = pi0, POS_SCALE

    def energy(self, acts, eef, target, weight):
        a = np.clip(acts[..., :QUERY_FREQ, :3], -1.0, 1.0)
        X = eef[:, None, None, :] + self.pos_scale * np.cumsum(a, axis=2)
        return 0.5 * np.sum(weight[:, None, None, :] * (X - target[:, None, None, :]) ** 2, axis=(2, 3))

    def __call__(self, obs_list, x_T, k, n, eef, target, active, weight, force=False):
        b, (H, A) = len(obs_list), x_T.shape[1:]
        rng = np.random.default_rng(int(np.abs(x_T[:, 0, 0]).sum() * 1e6) % 2**32)
        w = rng.standard_normal((b, n, H, A)).astype(np.float32)
        w[:, 0] = x_T
        kk = np.full((b, n), k, np.int32)
        kk[:, 0] = 0
        acts = self.pi0.infer([o for o in obs_list for _ in range(n)], np.repeat(x_T, n, axis=0),
                              kk.reshape(-1), w.reshape(b * n, H, A)).reshape(b, n, H, -1)
        e = self.energy(acts, eef, target, weight)  # (b, n)
        idx = np.ones(b, int) if force else np.where(active > 0, e.argmin(axis=1), 0)
        rows = np.arange(b)
        return acts[rows, idx], acts[:, 0], e[rows, idx], e[:, 0], (idx > 0).astype(np.float32)


def parse_select(cond):
    """'b3:8' -> (k=3, n=8, force=False); 'r3' -> (k=3, n=2, force=True), the energy-free re-noise at step 3."""
    if cond.startswith("r"):
        return int(cond[1:]), 2, True
    k, n = cond[1:].split(":")
    return int(k), int(n), False


def run_condition(venv, guided, cond, items, a, select=None):
    """items: [(task, global init index)]. Returns one dict per episode. Conditions "b<k>:<n>" use `select`."""
    branch = cond[0] in "br" and cond != "base"
    mask, lam = (None, None) if branch else parse_condition(cond, guided.pi0.num_steps)
    H, A = guided.pi0.horizon, guided.pi0.action_dim
    queue, live, rows = list(items), {}, []

    def start(i):
        task, g = queue.pop(0)
        obs = venv.reset([i], [g])[0]
        instr = obs["interest"][0]
        obj = episode_target(obs, a.energy, a.seed, task, g)
        live[i] = dict(task=task, g=g, obs=obs, obj=obj, z0=float(obs["objects"][obj][2]), steps=0, chunk=0,
                       disp=[], applied=[], e_g=[], e_u=[], active_chunks=0, lifted=False, sample_s=[],
                       instr=instr, z0_instr=float(obs["objects"][instr][2]), lifted_instr=False,
                       z0_all={o: float(p[2]) for o, p in obs["objects"].items() if not o.endswith("_to_robot0_eef")},
                       first_lifted="")

    for i in range(min(venv.n, len(queue))):
        start(i)
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        x_T = np.stack([np.random.default_rng([a.seed, e["task"], e["g"], e["chunk"]]).standard_normal((H, A))
                        for e in eps]).astype(np.float32)
        eef = np.stack([e["obs"]["state"][:3] for e in eps]).astype(np.float32)
        target, weight, active = energy_inputs(a.energy, eps)
        t0 = time.time()
        if branch:
            k, n, force = parse_select(cond)
            a_g, a_u, e_g, e_u, applied = select([policy_obs(e["obs"], a.prompt) for e in eps], x_T, k, n, eef,
                                                 target, active, weight, force=force)
        else:
            a_g, a_u, e_g, e_u, applied = guided([policy_obs(e["obs"], a.prompt) for e in eps], x_T, mask, lam,
                                                 a.alpha, eef, target, active, weight)
        call_s = time.time() - t0
        results = venv.step_chunk(ids, [a_g[j, :QUERY_FREQ] for j in range(len(ids))])
        for j, (i, e) in enumerate(zip(ids, eps)):
            obs, n, success = results[j]
            e["disp"].append(float(np.linalg.norm(a_g[j, :QUERY_FREQ] - a_u[j, :QUERY_FREQ], axis=-1).mean()))
            e["sample_s"].append(call_s)
            if active[j]:
                e["active_chunks"] += 1
                e["applied"].append(float(applied[j]))
                e["e_g"].append(float(e_g[j]))
                e["e_u"].append(float(e_u[j]))
            e["obs"], e["steps"], e["chunk"] = obs, e["steps"] + n, e["chunk"] + 1
            e["lifted"] = e["lifted"] or float(obs["objects"][e["obj"]][2]) > e["z0"] + LIFT
            e["lifted_instr"] = e["lifted_instr"] or float(obs["objects"][e["instr"]][2]) > e["z0_instr"] + LIFT
            if not e["first_lifted"]:  # which object the policy picked up first (any object, 3 cm)
                up = [o for o, z0 in e["z0_all"].items() if float(obs["objects"][o][2]) > z0 + LIFT]
                e["first_lifted"] = up[0] if up else ""
            over = e["steps"] >= venv.max_steps or (a.max_chunks is not None and e["chunk"] >= a.max_chunks)
            over = over or (a.energy == "redirect" and e["lifted"])  # redirect achieved: stop
            if success or over:
                mean = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
                rows.append(dict(condition=cond, task=e["task"], init=e["g"] - venv.offsets[venv.task_index(e["g"])],
                                 success=int(success), steps=e["steps"], lifted=int(e["lifted"]),
                                 lifted_instr=int(e["lifted_instr"]), target_obj=e["obj"],
                                 first_lifted=e["first_lifted"],
                                 active_chunks=e["active_chunks"], disp=mean(e["disp"]),
                                 applied=mean(e["applied"]), energy_guided=mean(e["e_g"]),
                                 energy_unguided=mean(e["e_u"]), sample_s=mean(e["sample_s"])))
                del live[i]
                if queue:
                    start(i)
    return rows


def main():
    a = parse()
    from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv
    from adsrl_pi0.sampler import SteeredPi0

    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    path = os.path.join(a.out, "episodes.csv")
    done = {(r["condition"], int(r["task"])) for r in csv.DictReader(open(path))} if os.path.exists(path) else set()
    pi0 = SteeredPi0.load_model("pi05")
    guided = Guided(pi0, a.full_jacobian)
    venv = MultiTaskLiberoVecEnv(a.n_envs, a.tasks, suite=a.suite, seed=a.seed, with_objects=True)
    for cond in a.conditions:
        t0 = time.time()
        for j, task in enumerate(a.tasks):  # saved per (condition, task): a preempted job loses at most one task
            if (cond, task) in done:
                continue
            items = [(task, int(venv.offsets[j] + i)) for i in range(a.init_lo, a.init_hi)]
            rows = run_condition(venv, guided, cond, items, a)
            append_rows(path, rows)
        rows = [r for r in csv.DictReader(open(path)) if r["condition"] == cond]
        m = lambda key: np.nanmean([float(r[key]) for r in rows])  # noqa: E731
        print(f"[{cond}] success {m('success'):.3f} disp {m('disp'):.4f} energy {m('energy_guided'):.4f} vs unguided "
              f"{m('energy_unguided'):.4f} ({len(rows)} eps, {time.time() - t0:.0f}s this start)", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
