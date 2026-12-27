"""exp34 (robotics): prompt-induced vs noise-induced variance of pi0.5 on LIBERO-Object, and when each is decided.

Every LIBERO-Object scene holds several graspable objects; the task prompt names one of them. Prompts per initial state:
the real task prompt (instructed object), the same sentence naming each other object in the scene ("other"), and the
vague prompt "pick up the object and place it in the basket" (exp21's generic prompt: the noise must pick the object).

--mode actions (first chunk of the initial state; M noises shared across prompts):
  decomp  the executed chunk (first 10 steps x 7 real dims, normalized model space): total / between-prompt /
          within-prompt (noise) variance over the specific prompts; noise variance of each prompt alone (vague vs
          specific); "intended object" of each sample = the scene object whose direction from the end effector best
          matches the chunk's cumulative xyz displacement (cosine), and its entropy over noises per prompt.
  swap    prompt A for flow steps j < k, prompt B for j >= k (k = 0: all B; k = 10: all A), pairs (vague -> instr),
          (other -> instr), (instr -> other). Records the intended object and the position of the chunk between the
          two prompts' mean chunks (0 = B, 1 = A).
  branch  noise resolution at flow step k: R re-noised branches (the DSRL re-noising of steered_sample_actions: clean
          estimate at step k mixed with fresh noise) under the same prompt. value2 = within-branch variance; analysis
          takes rho_noise(k) = 1 - vb(k) / vb(0) (k = 0 branches are independent samples, M x R of them; the gripper
          channel makes small-M variances noisy). value3 = intended-object agreement.
--mode rollout: full episodes; in every chunk the sampler uses prompt A before flow step k and the real prompt after it
  (conditions vague, instr, swapV<k> = vague -> instr at k, swapO<k> = a seeded other object's prompt -> instr at k).
  Records success and first_lifted (exp21), per episode.
"""
import argparse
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
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from adsrl_pi0.sampler import NUM_STEPS, _velocity, module_jit_fn  # noqa: E402
from cvn_common import LIFT, QUERY_FREQ, VAGUE, Writer, entropy, flat, intended, scene_prompts  # noqa: E402

NO_BRANCH = 99


def swap_sample(model, obs_a, obs_b, x_T, k_swap, k_branch, w, num_steps=NUM_STEPS):
    """openpi pi0.5 flow sampling with prompt A's prefix for steps j < k_swap and prompt B's from k_swap on, and the
    steered_sample_actions re-noising at step k_branch (NO_BRANCH: none). k_swap, k_branch: (B,) ints."""
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    def prefix(obs):
        obs = _model.preprocess_observation(None, obs, train=False)
        tokens, mask, ar = model.embed_prefix(obs)
        _, kv = model.PaliGemma.llm([tokens, None], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, 1) - 1)
        return obs, mask, kv

    oa, ma, kva = prefix(obs_a)
    ob, mb, kvb = prefix(obs_b)
    b = x_T.shape[0]
    ks = jnp.asarray(k_swap, jnp.int32).reshape(b, 1, 1)
    kb = jnp.asarray(k_branch, jnp.int32).reshape(b, 1, 1)
    dt = -1.0 / num_steps

    def step(carry):
        x, t, j = carry
        v = jnp.where(j < ks, _velocity(model, oa, ma, kva, x, t), _velocity(model, ob, mb, kvb, x, t))
        t_next = t + dt
        x_next = jnp.where(kb == j + 1, t_next * w + (1.0 - t_next) * (x - t * v), x + dt * v)
        return x_next, t_next, j + 1

    x0 = jnp.where(kb == 0, w, x_T)
    out, _, _ = jax.lax.while_loop(lambda c: c[1] >= -dt / 2, step, (x0, 1.0, jnp.int32(0)))
    return out


class Swapper:
    def __init__(self, pi0, batch):
        self.pi0, self.batch = pi0, batch
        self._f = module_jit_fn(swap_sample, pi0.model, static_argnames=("num_steps",))

    def __call__(self, obs_a, obs_b, x_T, k_swap, k_branch, w):
        """Lists of B policy inputs; returns (normalized actions (B, H, A), env actions (B, H, 7))."""
        outs, envs = [], []
        for s in range(0, len(obs_a), self.batch):
            sl = slice(s, s + self.batch)
            n = len(obs_a[sl])
            pad = self.batch - n
            pa = list(obs_a[sl]) + [obs_a[sl][0]] * pad
            pb = list(obs_b[sl]) + [obs_b[sl][0]] * pad
            padv = lambda x: np.concatenate([x, np.repeat(x[:1], pad, 0)]) if pad else x  # noqa: E731
            oa, state = self.pi0.prepare(pa)
            ob, _ = self.pi0.prepare(pb)
            a = self._f(oa, ob, padv(x_T[sl]), padv(k_swap[sl]), padv(k_branch[sl]), padv(w[sl]),
                        num_steps=self.pi0.num_steps)
            a = np.asarray(a)[:n]
            env = self.pi0.policy._output_transform({"state": np.asarray(state)[:n], "actions": a})["actions"]
            outs.append(a)
            envs.append(np.asarray(env))
        return np.concatenate(outs), np.concatenate(envs)












def actions_mode(a, pi0, sw, venv, writer):
    H, A, K = pi0.horizon, pi0.action_dim, pi0.num_steps
    done = {(int(r[1]), int(r[2])) for r in writer.done if r[0] == "state_done"}
    for task_j, task in enumerate(a.tasks):
        for init in range(a.init_lo, a.init_hi):
            if (task, init) in done:
                continue
            t0 = time.time()
            obs = venv.reset([0], [int(venv.offsets[task_j] + init)])[0]
            prompts, instr = scene_prompts(obs)
            objs = list(prompts)
            names = objs + ["__vague__"]
            pin = {o: dict(obs["pi0"], prompt=p) for o, p in prompts.items()}
            pin["__vague__"] = dict(obs["pi0"], prompt=VAGUE)
            M = a.n_noise
            x_T = np.random.default_rng([a.seed, task, init]).standard_normal((M, H, A)).astype(np.float32)
            base = dict(task=task, init=init, instr=instr, n_objects=len(objs))

            def row(**kw):
                writer.writerow({**base, **kw})

            # decomposition: every prompt x the same M noises, no swap, no branch
            P = len(names)
            obs_l = [pin[nm] for nm in names for _ in range(M)]
            xs = np.tile(x_T, (P, 1, 1))
            act, env = sw(obs_l, obs_l, xs, np.zeros(P * M, np.int32), np.full(P * M, NO_BRANCH, np.int32), xs)
            f = flat(act).reshape(P, M, -1)
            io = intended(env, obs, objs).reshape(P, M)
            mean_p = f[:len(objs)].mean(1)
            spec = f[:len(objs)]
            total = float(((spec - spec.reshape(-1, spec.shape[-1]).mean(0)) ** 2).sum(-1).mean())
            between = float(((mean_p - mean_p.mean(0)) ** 2).sum(-1).mean())
            within = float(((spec - mean_p[:, None]) ** 2).sum(-1).mean())
            row(measure="decomp", value=total, value2=between, value3=within)
            for pi, nm in enumerate(names):
                vn = float(((f[pi] - f[pi].mean(0)) ** 2).sum(-1).mean() * M / (M - 1))
                target = objs.index(nm) if nm in objs else -1
                row(measure="prompt_stats", prompt=nm, value=vn, value2=entropy(io[pi]),
                    value3=float((io[pi] == target).mean()) if target >= 0 else float((io[pi] == objs.index(instr)).mean()))
            means = {nm: f[pi].mean(0) for pi, nm in enumerate(names)}

            # swap: A before k, B from k on
            others = [o for o in objs if o != instr]
            rng_o = np.random.default_rng([a.seed, task, init, 11])
            others = [others[i] for i in sorted(rng_o.choice(len(others), min(a.n_other, len(others)), replace=False))]
            pairs = [("__vague__", instr)] + [(o, instr) for o in others] + [(instr, o) for o in others]
            ks = list(range(K + 1))
            obs_a, obs_b, kk, meta = [], [], [], []
            for (pa_, pb_) in pairs:
                for k in ks:
                    obs_a += [pin[pa_]] * M
                    obs_b += [pin[pb_]] * M
                    kk += [k] * M
                    meta.append((pa_, pb_, k))
            n = len(kk)
            xs = np.tile(x_T, (n // M, 1, 1))
            act, env = sw(obs_a, obs_b, xs, np.asarray(kk, np.int32), np.full(n, NO_BRANCH, np.int32), xs)
            fs, io_s = flat(act), intended(env, obs, objs)
            for mi, (pa_, pb_, k) in enumerate(meta):
                sl = slice(mi * M, (mi + 1) * M)
                d = means[pa_] - means[pb_]
                pos = ((fs[sl] - means[pb_]) @ d) / (d @ d + 1e-12)
                ia = objs.index(pa_) if pa_ in objs else -1
                ib = objs.index(pb_)
                row(measure="swap", prompt=f"{pa_}->{pb_}", k=k, value=float(np.mean(pos)),
                    value2=float((io_s[sl] == ia).mean()) if ia >= 0 else float("nan"),
                    value3=float((io_s[sl] == ib).mean()))

            # branch: noise resolution under the instructed and the vague prompt
            R = a.n_branch
            for nm in (instr, "__vague__"):
                pi = names.index(nm)
                v_noise = float(((f[pi] - f[pi].mean(0)) ** 2).sum(-1).mean() * M / (M - 1))
                for k in range(K):
                    wR = np.random.default_rng([a.seed, task, init, k, 7]).standard_normal((M * R, H, A)).astype(
                        np.float32)
                    xs = np.repeat(x_T, R, 0)
                    ol = [pin[nm]] * (M * R)
                    act, env = sw(ol, ol, xs, np.zeros(M * R, np.int32), np.full(M * R, k, np.int32), wR)
                    fb = flat(act).reshape(M, R, -1)
                    vb = float(((fb - fb.mean(1, keepdims=True)) ** 2).sum(-1).mean() * R / (R - 1))
                    agree = float((intended(env, obs, objs).reshape(M, R) == io[pi][:, None]).mean())
                    row(measure="branch", prompt=nm, k=k, value=1 - vb / v_noise, value2=vb, value3=agree)
            row(measure="state_done", value=time.time() - t0)
            writer.fh.flush()
            print(f"[actions] task {task} init {init}: {len(objs)} objects, {time.time() - t0:.0f}s", flush=True)


def rollout_mode(a, pi0, sw, venv, writer):
    """Episodes per condition; one condition = (prompt A kind, k_swap)."""
    H, A, K = pi0.horizon, pi0.action_dim, pi0.num_steps
    for cond in a.conditions:
        if cond == "vague":
            kind, k = "vague", K
        elif cond == "instr":
            kind, k = "instr", 0
        else:
            kind, k = {"V": "vague", "O": "other"}[cond[4]], int(cond[5:])
        for task_j, task in enumerate(a.tasks):
            if (cond, task) in writer.done:
                continue
            queue = [(task, int(venv.offsets[task_j] + i), i) for i in range(a.init_lo, a.init_hi)
                     for _ in range(a.reps)]
            queue = [(t, g, i, r % a.reps) for r, (t, g, i) in enumerate(queue)]
            live, rows = {}, []

            def start(slot):
                t, g, i, rep = queue.pop(0)
                obs = venv.reset([slot], [g])[0]
                prompts, instr = scene_prompts(obs)
                others = sorted(o for o in prompts if o != instr)
                other = others[np.random.default_rng([a.seed, t, i, rep, 3]).integers(len(others))]
                pa = {"vague": VAGUE, "instr": prompts[instr], "other": prompts[other]}[kind]
                live[slot] = dict(t=t, i=i, rep=rep, obs=obs, instr=instr, other=other, pa=pa, chunk=0, steps=0,
                                  z0={o: float(p[2]) for o, p in obs["objects"].items()
                                      if not o.endswith("_to_robot0_eef")}, first="")

            for s in range(min(venv.n, len(queue))):
                start(s)
            while live:
                ids = sorted(live)
                eps = [live[s] for s in ids]
                x_T = np.stack([np.random.default_rng([a.seed, e["t"], e["i"], e["rep"], e["chunk"]]).standard_normal(
                    (H, A)) for e in eps]).astype(np.float32)
                oa = [dict(e["obs"]["pi0"], prompt=e["pa"]) for e in eps]
                ob = [e["obs"]["pi0"] for e in eps]
                _, env = sw(oa, ob, x_T, np.full(len(eps), k, np.int32), np.full(len(eps), NO_BRANCH, np.int32), x_T)
                res = venv.step_chunk(ids, [env[j, :QUERY_FREQ] for j in range(len(ids))])
                for j, (s, e) in enumerate(zip(ids, eps)):
                    obs, nst, success = res[j]
                    e["obs"], e["steps"], e["chunk"] = obs, e["steps"] + nst, e["chunk"] + 1
                    if not e["first"]:
                        up = [o for o, z in e["z0"].items() if float(obs["objects"][o][2]) > z + LIFT]
                        e["first"] = up[0] if up else ""
                    if success or e["steps"] >= venv.max_steps:
                        rows.append(dict(measure="episode", condition=cond, task=e["t"], init=e["i"], rep=e["rep"],
                                         instr=e["instr"], prompt=e["other"] if kind == "other" else kind, k=k,
                                         value=int(success), value2=e["steps"], first_lifted=e["first"]))
                        del live[s]
                        if queue:
                            start(s)
            for r in rows:
                writer.writerow(r)
            writer.fh.flush()
            sr = np.mean([r["value"] for r in rows])
            fi = np.mean([r["first_lifted"] == r["instr"] for r in rows])
            print(f"[rollout] {cond} task {task}: success {sr:.2f}, first-lifted instructed {fi:.2f} ({len(rows)} eps)",
                  flush=True)



def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["actions", "rollout"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--suite", default="libero_object")
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--init_lo", type=int, default=0)
    p.add_argument("--init_hi", type=int, default=10)
    p.add_argument("--n_noise", type=int, default=16)
    p.add_argument("--n_branch", type=int, default=4)
    p.add_argument("--n_other", type=int, default=2, help="actions: other-object prompts used in swap pairs (seeded)")
    p.add_argument("--conditions", nargs="*", default=["vague", "instr", "swapV2", "swapV4", "swapV6", "swapV8",
                                                       "swapO2", "swapO4", "swapO6", "swapO8"])
    p.add_argument("--reps", type=int, default=2, help="rollout: episodes per init state (different noise)")
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from adsrl_pi0.env_multitask import MultiTaskLiberoVecEnv
    from adsrl_pi0.sampler import SteeredPi0

    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, f"meta_{a.mode}.json"), "w"), indent=1)
    pi0 = SteeredPi0.load_model("pi05")
    sw = Swapper(pi0, a.batch)
    if a.mode == "actions":
        writer = Writer(os.path.join(a.out, "actions.csv"), lambda r: (r["measure"], r["task"], r["init"]))
        venv = MultiTaskLiberoVecEnv(1, a.tasks, suite=a.suite, seed=a.seed, with_objects=True)
        actions_mode(a, pi0, sw, venv, writer)
    else:
        writer = Writer(os.path.join(a.out, "rollouts.csv"), lambda r: (r["condition"], int(r["task"])))
        venv = MultiTaskLiberoVecEnv(a.n_envs, a.tasks, suite=a.suite, seed=a.seed, with_objects=True)
        rollout_mode(a, pi0, sw, venv, writer)
    venv.close()


if __name__ == "__main__":
    main()
