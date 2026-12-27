"""exp38 Q5: OmniGuide-style gradient guidance of pi0.5 on RoboCasa365, at ONE flow step k, a window of steps, or every
step, with the gradient backpropagated through the action network (adsrl_pi0/guidance.py, full_jacobian=1) or with
the identity Jacobian (full_jacobian=0). Same model, tasks and eval scenes as the exp38 DSRL runs, so each task gets
the k-curve of both method families.

Energy ("reach", exp19's default): an end-effector attractor to the task's object `--obj` (RoboCasa's "obj", the item
to pick), on until the object is lifted 3 cm. "place" (exp19's place): after the lift, the attractor moves to PLACE_Z
above the receptacle `--place_obj` and stays on. Everything is in the mobile base's frame, the frame of the arm's delta
end-effector actions (OSC_POSE, input_ref_frame "base", 0.05 m per unit action) and of
state.end_effector_position_relative; the object comes from RoboCasaVecEnv.where. The executed part of the chunk
(the first REPLAN_STEPS = 5 actions, env units, clipped to [-1, 1]) is integrated from the current end effector with
--pos_scale m per unit action, which the gate measures (the nominal 0.05 overestimates what the arm realizes in a chunk:
LIBERO's realized / nominal was 0.246).

Conditions: "base" (no guidance), "k<j>:<lambda>" step j only, "k<a>-<b>:<lambda>" steps a..b, "all:<lambda>";
"bon<k>:<N>" / "bonr<k>:<N>" (random-pick control) best-of-N noise selection at step k by the same energy, without gradients (the selection family on the
same energy, for Q5's same-task comparison of method families).
Episodes: reset seeds first_scene..first_scene+n_episodes-1 (default 0..49 = the DSRL evals' scenes); x_T is seeded by (seed, scene, chunk), so all conditions
start from the same noise, and every chunk also samples the unguided chunk from the same x_T (action change `disp`).
Rows are appended to episodes.csv per condition (requeue-safe at that granularity).

    python scripts/exp38/robocasa_guidance.py --task PickPlaceToasterToCounter --gate --out <dir>
    python scripts/exp38/robocasa_guidance.py --task PickPlaceToasterToCounter --pos_scale 0.0123 \
        --conditions base k0:4 k3:4 k6:4 k9:4 all:4 --out <dir>
"""
import argparse
import csv
import functools
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts", "exp19"))

from pi05_guidance import parse_condition  # noqa: E402

from adsrl_gr00t.env import RoboCasaVecEnv  # noqa: E402
from adsrl_pi0.guidance import OSC_POS_SCALE  # noqa: E402
from adsrl_pi0.robocasa import ACTION_KEYS, REPLAN_STEPS, SteeredPi05RoboCasa, env_actions, pi05_obs  # noqa: E402

LIFT = 0.03  # m above the object's starting height at which it counts as lifted (exp19)
PLACE_Z = 0.10  # m: "place" target height above the receptacle after the lift (exp19's PLACE_Z)
EEF_KEY = "state.end_effector_position_relative"


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--obj", default="obj", help="RoboCasa object name of the attractor target")
    p.add_argument("--energy", choices=["reach", "place"], default="reach",
                   help="reach: attractor to --obj until lifted; place: then to PLACE_Z above --place_obj")
    p.add_argument("--place_obj", default="plate")
    p.add_argument("--conditions", nargs="+", default=["base"])
    p.add_argument("--pos_scale", type=float, default=None, help="m per unit action; required unless --gate")
    p.add_argument("--alpha", type=float, default=1.0, help="per-sample L2 clip of the energy gradient")
    p.add_argument("--full_jacobian", type=int, default=1)
    p.add_argument("--n_episodes", type=int, default=50)
    p.add_argument("--first_scene", type=int, default=0, help="reset seeds first_scene .. first_scene+n_episodes-1")
    p.add_argument("--n_envs", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gate", action="store_true", help="parity, energy and kinematics checks instead of episodes")
    p.add_argument("--gate_one_jacobian", action="store_true", help="gate only --full_jacobian (default: both)")
    p.add_argument("--out", required=True)
    return p.parse_args()


class Guided:
    """Batched guided sampling (exp19's Guided with RoboCasa's executed length and per-sample output transform)."""

    def __init__(self, pi, full_jacobian, pos_scale):
        import openpi.transforms as T

        from adsrl_pi0.guidance import guided_sample_actions, unnormalize_fn
        from adsrl_pi0.sampler import module_jit_fn

        un = [t for t in pi.policy._output_transform.transforms if isinstance(t, T.Unnormalize)]
        assert len(un) == 1, un
        fn = functools.partial(guided_sample_actions, unnorm=unnormalize_fn(un[0].norm_stats, un[0].use_quantiles),
                               pos_scale=pos_scale)
        self.pi = pi
        self.fn = module_jit_fn(fn, pi.model, static_argnames=("n_exec", "num_steps", "full_jacobian"))
        self.full_jacobian = bool(full_jacobian)

    def __call__(self, ins, x_T, mask, lam, alpha, eef, target, active):
        """ins: pi05_obs inputs. Returns env-space guided and unguided chunks (B, 50, 12), energies, applied norm."""
        b = len(ins)
        bp = (1 << (b - 1).bit_length()) if b <= 4 else -(-b // 4) * 4
        pad = lambda x: np.concatenate([x, np.repeat(x[:1], bp - b, axis=0)]) if bp > b else x  # noqa: E731
        observation, state = self.pi.prepare(list(ins) + [ins[0]] * (bp - b))
        out = self.fn(observation, pad(x_T), mask, np.float32(lam), np.float32(alpha), pad(eef), pad(target),
                      pad(active), pad(np.ones_like(target)), n_exec=REPLAN_STEPS, num_steps=self.pi.num_steps,
                      full_jacobian=self.full_jacobian)
        a_g, a_u, e_g, e_u, applied = (np.asarray(o)[:b] for o in out)
        state = np.asarray(state)
        env = lambda a: np.stack([np.asarray(  # noqa: E731  (per sample: RobocasaOutputs slices the last axis)
            self.pi.policy._output_transform({"state": state[i], "actions": a[i]})["actions"]) for i in range(b)])
        return env(a_g), env(a_u), e_g, e_u, applied


def where(venv, ids, name):
    """(target (B, 3) in the base frame, world z (B,))."""
    w = venv.where(ids, name)
    return np.stack([p for p, _ in w]).astype(np.float32), np.array([z for _, z in w])


def numpy_energy(acts, eef, target, active, pos_scale):
    """adsrl_pi0.guidance.ee_attractor_energy on env-space chunks (B, H, 12): waypoints from the first REPLAN_STEPS."""
    X = eef[:, None, :] + pos_scale * np.cumsum(np.clip(acts[:, :REPLAN_STEPS, :3], -1, 1), axis=1)
    return 0.5 * ((X - target[:, None, :]) ** 2).sum((1, 2)) * active


class Selected:
    """Best-of-N noise selection at flow step k by the guidance energy (condition 'bon<k>:<N>'): N re-noised candidates
    at step k (fresh w; at k = 0, N fresh x_T), each run to the end with the unsteered sampler, the lowest-energy chunk
    is executed. Inactive samples (energy switched off) execute the unsteered chunk. Same return as Guided.
    pick='random' ('bonr<k>:<N>') executes a uniformly random candidate instead: the control for the selection itself."""

    def __init__(self, pi, k, n, pos_scale, seed, batch=16, pick="best"):
        self.pi, self.k, self.n, self.pos_scale, self.seed, self.batch, self.pick = pi, k, n, pos_scale, seed, batch, pick

    def __call__(self, ins, x_T, eef, target, active, keys):
        from adsrl_pi0.robocasa import infer

        b, n = len(ins), self.n
        w = np.stack([np.random.default_rng([self.seed, *key, 7]).standard_normal((n, *x_T.shape[1:]))
                      for key in keys]).astype(np.float32).reshape(b * n, *x_T.shape[1:])
        ins_r, xT_r = [o for o in ins for _ in range(n)], np.repeat(x_T, n, 0)
        ks = np.full(b * n, self.k, np.int32)
        cand = np.concatenate([infer(self.pi, ins_r[i:i + self.batch], xT_r[i:i + self.batch], ks[i:i + self.batch],
                                     w[i:i + self.batch]) for i in range(0, b * n, self.batch)]).reshape(b, n, *x_T.shape[1:2], -1)
        base = infer(self.pi, ins, x_T, np.zeros(b, np.int32), x_T)
        e = numpy_energy(cand.reshape(b * n, *cand.shape[2:]), np.repeat(eef, n, 0), np.repeat(target, n, 0),
                         np.ones(b * n, np.float32), self.pos_scale).reshape(b, n)
        best = e.argmin(1) if self.pick == "best" else np.array(
            [np.random.default_rng([self.seed, *key, 8]).integers(n) for key in keys])
        sel = np.where(active[:, None, None] > 0, cand[np.arange(b), best], base)
        e_u = numpy_energy(base, eef, target, active, self.pos_scale)
        return sel, base, numpy_energy(sel, eef, target, active, self.pos_scale), e_u, np.zeros(b, np.float32)


def run_condition(venv, guided, cond, a):
    H, A = guided.pi.horizon, guided.pi.action_dim
    selector = None
    if cond.startswith("bon"):
        pick = "random" if cond.startswith("bonr") else "best"
        k, n = cond[4 if pick == "random" else 3:].split(":")
        selector = Selected(guided.pi, int(k), int(n), a.pos_scale, a.seed, pick=pick)
    else:
        mask, lam = parse_condition(cond, guided.pi.num_steps)
    queue, live, rows = list(range(a.first_scene, a.first_scene + a.n_episodes)), {}, []

    def start(i):
        s = queue.pop(0)
        obs = venv.reset([i], [s])[0]
        live[i] = dict(scene=s, obs=obs, z0=where(venv, [i], a.obj)[1][0], steps=0, chunk=0, lifted=False,
                       disp=[], applied=[], e_g=[], e_u=[], active_chunks=0)

    for i in range(min(venv.n, len(queue))):
        start(i)
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        x_T = np.stack([np.random.default_rng([a.seed, e["scene"], e["chunk"]]).standard_normal((H, A))
                        for e in eps]).astype(np.float32)
        eef = np.stack([e["obs"][EEF_KEY][0] for e in eps]).astype(np.float32)
        target, _ = where(venv, ids, a.obj)
        lifted = np.array([e["lifted"] for e in eps])
        active = (~lifted).astype(np.float32)
        if a.energy == "place" and lifted.any():
            target[lifted] = where(venv, [i for i, l in zip(ids, lifted) if l], a.place_obj)[0] + [0, 0, PLACE_Z]
            active[:] = 1.0
        if selector is not None:
            a_g, a_u, e_g, e_u, applied = selector([pi05_obs(e["obs"]) for e in eps], x_T, eef, target, active,
                                                   [(e["scene"], e["chunk"]) for e in eps])
        else:
            a_g, a_u, e_g, e_u, applied = guided([pi05_obs(e["obs"]) for e in eps], x_T, mask, lam, a.alpha, eef,
                                                 target, active)
        results = venv.step_chunk(ids, [env_actions(a_g[j, :REPLAN_STEPS]) for j in range(len(ids))])
        _, z = where(venv, ids, a.obj)
        for j, (i, e) in enumerate(zip(ids, eps)):
            obs, n, success = results[j]
            e["disp"].append(float(np.linalg.norm(a_g[j, :REPLAN_STEPS] - a_u[j, :REPLAN_STEPS], axis=-1).mean()))
            if active[j]:
                e["active_chunks"] += 1
                e["applied"].append(float(applied[j]))
                e["e_g"].append(float(e_g[j]))
                e["e_u"].append(float(e_u[j]))
            e["obs"], e["steps"], e["chunk"] = obs, e["steps"] + n, e["chunk"] + 1
            e["lifted"] = e["lifted"] or z[j] > e["z0"] + LIFT
            if success or e["steps"] >= venv.max_steps:
                mean = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
                rows.append(dict(condition=cond, task=a.task, scene=e["scene"], success=int(success),
                                 steps=e["steps"], lifted=int(e["lifted"]), active_chunks=e["active_chunks"],
                                 disp=mean(e["disp"]), applied=mean(e["applied"]), energy_guided=mean(e["e_g"]),
                                 energy_unguided=mean(e["e_u"])))
                del live[i]
                if queue:
                    start(i)
    return rows


def gate(pol, venv, a):
    """1. parity: lambda = 0 gives the unguided chunk, equal to the DSRL sampler's unsteered chunk;
    2. energy: the guided chunk's energy falls with lambda (one step and every step, both Jacobians; --conditions
       replaces the default list, --pos_scale the nominal 0.05 in the energy);
    3. kinematics: the integrated waypoint 0.05 * cumsum(clip a[:5, :3]) vs the realized end-effector displacement
       (base frame) after each executed chunk of the unguided policy: least-squares ratio = the pos_scale fraction."""
    from adsrl_pi0.robocasa import infer

    pi, H, A, ids = pol.pi, pol.pi.horizon, pol.pi.action_dim, list(range(venv.n))
    obs = venv.reset(ids, ids)
    ins = [pi05_obs(o) for o in obs]
    x_T = np.random.default_rng(0).standard_normal((len(ids), H, A)).astype(np.float32)
    eef = np.stack([o[EEF_KEY][0] for o in obs]).astype(np.float32)
    target, _ = where(venv, ids, a.obj)
    print("eef (base frame)", eef[0], "target", target[0], "dist", np.linalg.norm(eef - target, axis=1).round(3))
    active = np.ones(len(ids), np.float32)
    ref = infer(pi, ins, x_T, np.zeros(len(ids), np.int32), x_T)
    for full in (a.full_jacobian,) if a.gate_one_jacobian else (1, 0):
        g = Guided(pi, full, a.pos_scale or OSC_POS_SCALE)
        a_g, a_u, *_ = g(ins, x_T, *parse_condition("base", pi.num_steps), a.alpha, eef, target, active)
        print(f"[parity full_jacobian={full}] |guided-unguided| {np.abs(a_g - a_u).max():.2e} "
              f"|unguided-sampler| {np.abs(a_u - ref).max():.2e}", flush=True)
        conds = a.conditions if a.conditions != ["base"] else ["k0:1", "k0:4", "k5:4", "k9:4", "all:1", "all:4", "all:16"]
        for cond in conds:
            a_g, a_u, e_g, e_u, applied = g(ins, x_T, *parse_condition(cond, pi.num_steps), a.alpha, eef, target,
                                            active)
            diff = a_g[:, :REPLAN_STEPS] - a_u[:, :REPLAN_STEPS]
            disp = np.linalg.norm(diff, axis=-1).mean()
            parts = " ".join(f"{key.split('.')[-1]} {np.linalg.norm(diff[..., lo:hi], axis=-1).mean():.4f}"
                             for key, lo, hi in ACTION_KEYS)
            print(f"[energy full_jacobian={full} {cond}] guided {e_g.mean():.5f} unguided {e_u.mean():.5f} "
                  f"disp {disp:.4f} applied {applied.mean():.3f} | {parts}", flush=True)
    pred, real = [], []
    for c in range(12):
        x0 = np.random.default_rng([1, c]).standard_normal((len(ids), H, A)).astype(np.float32)
        acts = infer(pi, [pi05_obs(o) for o in obs], x0, np.zeros(len(ids), np.int32), x0)
        before = np.stack([o[EEF_KEY][0] for o in obs])
        res = venv.step_chunk(ids, [env_actions(acts[j, :REPLAN_STEPS]) for j in ids])
        obs = [r[0] for r in res]
        real.append(np.stack([o[EEF_KEY][0] for o in obs]) - before)
        pred.append(OSC_POS_SCALE * np.clip(acts[:, :REPLAN_STEPS, :3], -1, 1).sum(1))
    pred, real = np.concatenate(pred), np.concatenate(real)
    ratio = float((pred * real).sum() / (pred * pred).sum())
    cos = (pred * real).sum(1) / (np.linalg.norm(pred, axis=1) * np.linalg.norm(real, axis=1) + 1e-12)
    print(f"[kinematics] {len(pred)} chunks: realized / nominal (least squares) {ratio:.3f}, direction cosine median "
          f"{np.median(cos):.3f} (mean {cos.mean():.3f}), |realized| mean {np.linalg.norm(real, axis=1).mean():.4f} m",
          flush=True)
    print(f"[kinematics] -> --pos_scale {OSC_POS_SCALE * ratio:.5f}", flush=True)


def main():
    a = parse()
    os.makedirs(a.out, exist_ok=True)
    pol = SteeredPi05RoboCasa()
    venv = RoboCasaVecEnv(a.n_envs, a.task)
    if a.gate:
        gate(pol, venv, a)
        venv.close()
        return
    assert a.pos_scale is not None, "--pos_scale comes from the gate"
    json.dump(vars(a), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    path = os.path.join(a.out, "episodes.csv")
    done = {r["condition"] for r in csv.DictReader(open(path))} if os.path.exists(path) else set()
    guided = Guided(pol.pi, a.full_jacobian, a.pos_scale)
    for cond in a.conditions:
        if cond in done:
            continue
        t0 = time.time()
        rows = run_condition(venv, guided, cond, a)
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        m = lambda key: np.nanmean([float(r[key]) for r in rows])  # noqa: E731
        print(f"[{cond}] success {m('success'):.3f} lifted {m('lifted'):.3f} disp {m('disp'):.4f} energy "
              f"{m('energy_guided'):.5f} vs unguided {m('energy_unguided'):.5f} ({len(rows)} eps, "
              f"{time.time() - t0:.0f}s)", flush=True)
    venv.close()


if __name__ == "__main__":
    main()
