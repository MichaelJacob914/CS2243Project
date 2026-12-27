"""exp34 (robotics) on SmolVLA: prompt-induced vs noise-induced variance on LIBERO-Object, and when the noise is resolved
(agenda item 4, VLA determinism, the new-VLA point next to pi0.5's cond_vs_noise_pi05.py).

Same measurements as the pi0.5 script WITHOUT its prompt swaps (user rule 2026-12-17: no mid-denoising instruction
swaps). Scenes: the 10 LIBERO-Object base tasks, unperturbed, through the LIBERO-Plus clone (env_plus; SmolVLA's venv has
no base LIBERO), default camera and robot (`<base>_view_0_0_100_0_0_initstate_0`, the plain twins of exp36's screen).
Tasks are indexed in sorted base-name order (recorded in meta).

--mode actions (first chunk of the initial state; M noises shared across prompts):
  decomp       executed chunk (first 10 steps x 7 real dims, normalized model space): total / between-prompt /
               within-prompt variance over the specific prompts (one per scene object).
  prompt_stats per prompt: noise variance of the chunk, intended-object entropy and hit rate (cvn_common.intended).
  branch       noise resolution at flow step k: R re-noised branches per base noise (SteeredSmolVLA's steering: clean
               estimate at step k mixed with fresh noise; k = 0 branches are independent samples). rho(k) = 1 - vb(k) /
               vb(0), and the branches' intended-object agreement with the unbranched sample. Instructed and vague prompt.
--mode rollout: full episodes under the vague and the instructed prompt; success and first_lifted (exp21) per episode.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cvn_common import LIFT, QUERY_FREQ, VAGUE, Writer, entropy, flat, intended, scene_prompts  # noqa: E402

SUITE = "libero_object"
PLAIN = "_view_0_0_100_0_0_initstate_0"


def base_tasks():
    """The 10 LIBERO-Object base tasks: base names of the camera variants, without the language-perturbed bases."""
    from adsrl_pi0.env_plus import base_name, classification

    bases = {base_name(e["name"]) for e in classification(SUITE) if "_view_" in e["name"]}
    tasks = sorted(b for b in bases if b.endswith("_in_the_basket"))
    assert len(tasks) == 10, tasks
    return tasks


class Sampler:
    """SmolVLA samples in batches: (normalized chunks, env-space chunks). k = num_steps: unsteered."""

    def __init__(self, pi0, batch):
        self.pi0, self.batch = pi0, batch

    def __call__(self, obs_list, x_T, k, w):
        k = np.broadcast_to(np.asarray(k, np.int64), (len(obs_list),))
        outs, envs = [], []
        for s in range(0, len(obs_list), self.batch):
            sl = slice(s, s + self.batch)
            out, _ = self.pi0.sample_normalized(obs_list[sl], x_T[sl], k[sl], w[sl])
            n_act = self.pi0.policy.config.action_feature.shape[0]
            env = self.pi0.post(torch.from_numpy(out[..., :n_act]).to(self.pi0.device)).float().cpu().numpy()
            outs.append(out)
            envs.append(env)
        return np.concatenate(outs), np.concatenate(envs)


def actions_mode(a, pi0, smp, venv, writer, tasks):
    H, A, K = pi0.horizon, pi0.action_dim, pi0.num_steps
    done = {(int(r[1]), int(r[2])) for r in writer.done if r[0] == "state_done"}
    for task in a.tasks:
        for init in range(a.init_lo, a.init_hi):
            if (task, init) in done:
                continue
            t0 = time.time()
            obs = venv.reset([0], [venv.episode_index[(task, init)]])[0]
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

            # decomposition: every prompt x the same M noises, unsteered
            P = len(names)
            xs = np.tile(x_T, (P, 1, 1))
            act, env = smp([pin[nm] for nm in names for _ in range(M)], xs, K, xs)
            f = flat(act).reshape(P, M, -1)
            io = intended(env, obs, objs).reshape(P, M)
            spec = f[:len(objs)]
            mean_p = spec.mean(1)
            total = float(((spec - spec.reshape(-1, spec.shape[-1]).mean(0)) ** 2).sum(-1).mean())
            between = float(((mean_p - mean_p.mean(0)) ** 2).sum(-1).mean())
            within = float(((spec - mean_p[:, None]) ** 2).sum(-1).mean())
            row(measure="decomp", value=total, value2=between, value3=within)
            for pi, nm in enumerate(names):
                vn = float(((f[pi] - f[pi].mean(0)) ** 2).sum(-1).mean() * M / (M - 1))
                target = objs.index(nm) if nm in objs else objs.index(instr)
                row(measure="prompt_stats", prompt=nm, value=vn, value2=entropy(io[pi]),
                    value3=float((io[pi] == target).mean()))

            # branch: noise resolution under the instructed and the vague prompt
            R = a.n_branch
            for nm in (instr, "__vague__"):
                pi = names.index(nm)
                for k in range(K):
                    wR = np.random.default_rng([a.seed, task, init, k, 7]).standard_normal((M * R, H, A)).astype(
                        np.float32)
                    act, env = smp([pin[nm]] * (M * R), np.repeat(x_T, R, 0), k, wR)
                    fb = flat(act).reshape(M, R, -1)
                    vb = float(((fb - fb.mean(1, keepdims=True)) ** 2).sum(-1).mean() * R / (R - 1))
                    agree = float((intended(env, obs, objs).reshape(M, R) == io[pi][:, None]).mean())
                    row(measure="branch", prompt=nm, k=k, value2=vb, value3=agree)
            row(measure="state_done", value=time.time() - t0)
            writer.fh.flush()
            print(f"[actions] task {task} ({tasks[task]}) init {init}: {len(objs)} objects, {time.time() - t0:.0f}s",
                  flush=True)


def rollout_mode(a, pi0, smp, venv, writer, tasks):
    """Episodes under the vague or the instructed prompt (every chunk, every flow step)."""
    H, A, K = pi0.horizon, pi0.action_dim, pi0.num_steps
    for cond in a.conditions:
        for task in a.tasks:
            if (cond, task) in writer.done:
                continue
            queue = [(task, i, r) for i in range(a.init_lo, a.init_hi) for r in range(a.reps)]
            live, rows = {}, []

            def start(slot):
                t, i, rep = queue.pop(0)
                obs = venv.reset([slot], [venv.episode_index[(t, i)]])[0]
                _, instr = scene_prompts(obs)
                live[slot] = dict(t=t, i=i, rep=rep, obs=obs, instr=instr, chunk=0, steps=0, first="",
                                  z0={o: float(p[2]) for o, p in obs["objects"].items()
                                      if not o.endswith("_to_robot0_eef")})

            for s in range(min(venv.n, len(queue))):
                start(s)
            while live:
                ids = sorted(live)
                eps = [live[s] for s in ids]
                x_T = np.stack([np.random.default_rng([a.seed, e["t"], e["i"], e["rep"], e["chunk"]]).standard_normal(
                    (H, A)) for e in eps]).astype(np.float32)
                ol = [dict(e["obs"]["pi0"], prompt=VAGUE) if cond == "vague" else e["obs"]["pi0"] for e in eps]
                _, env = smp(ol, x_T, K, x_T)
                res = venv.step_chunk(ids, [env[j, :QUERY_FREQ] for j in range(len(ids))])
                for j, (s, e) in enumerate(zip(ids, eps)):
                    obs, nst, success = res[j]
                    e["obs"], e["steps"], e["chunk"] = obs, e["steps"] + nst, e["chunk"] + 1
                    if not e["first"]:
                        up = [o for o, z in e["z0"].items() if float(obs["objects"][o][2]) > z + LIFT]
                        e["first"] = up[0] if up else ""
                    if success or e["steps"] >= venv.max_steps:
                        rows.append(dict(measure="episode", condition=cond, task=e["t"], init=e["i"], rep=e["rep"],
                                         instr=e["instr"], prompt=cond, value=int(success), value2=e["steps"],
                                         first_lifted=e["first"]))
                        del live[s]
                        if queue:
                            start(s)
            for r in rows:
                writer.writerow(r)
            writer.fh.flush()
            sr = np.mean([r["value"] for r in rows])
            fi = np.mean([r["first_lifted"] == r["instr"] for r in rows])
            print(f"[rollout] {cond} task {task} ({tasks[task]}): success {sr:.2f}, first-lifted instructed {fi:.2f} "
                  f"({len(rows)} eps)", flush=True)


def make_env(n_envs, tasks, a):
    """PlusLiberoVecEnv over the plain twins of the chosen tasks, init states init_lo..init_hi-1; episode_index maps
    (task, init) to the env's episode id."""
    from adsrl_pi0.env_plus import PlusLiberoVecEnv

    pairs = [(t, i) for t in a.tasks for i in range(a.init_lo, a.init_hi)]
    venv = PlusLiberoVecEnv(n_envs, SUITE, [(tasks[t] + PLAIN, i) for t, i in pairs], seed=a.seed,
                            obs_format="smolvla", with_objects=True)
    venv.episode_index = {p: j for j, p in enumerate(pairs)}
    return venv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["actions", "rollout"], required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(10)))
    p.add_argument("--init_lo", type=int, default=0)
    p.add_argument("--init_hi", type=int, default=3)
    p.add_argument("--n_noise", type=int, default=16)
    p.add_argument("--n_branch", type=int, default=4)
    p.add_argument("--conditions", nargs="*", default=["vague", "instr"])
    p.add_argument("--reps", type=int, default=2, help="rollout: episodes per init state (different noise)")
    p.add_argument("--n_envs", type=int, default=8)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    from adsrl_smolvla.policy import SteeredSmolVLA

    tasks = base_tasks()
    os.makedirs(a.out, exist_ok=True)
    json.dump({**vars(a), "task_names": tasks}, open(os.path.join(a.out, f"meta_{a.mode}.json"), "w"), indent=1)
    pi0 = SteeredSmolVLA.load_model()
    smp = Sampler(pi0, a.batch)
    if a.mode == "actions":
        writer = Writer(os.path.join(a.out, "actions.csv"), lambda r: (r["measure"], r["task"], r["init"]))
        venv = make_env(1, tasks, a)
        actions_mode(a, pi0, smp, venv, writer, tasks)
    else:
        writer = Writer(os.path.join(a.out, "rollouts.csv"), lambda r: (r["condition"], int(r["task"])))
        venv = make_env(a.n_envs, tasks, a)
        rollout_mode(a, pi0, smp, venv, writer, tasks)
    venv.close()


if __name__ == "__main__":
    main()
