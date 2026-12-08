"""exp21: decision-changing test-time steering of DPPO's D3IL Avoid m1 policy (avoid_m1, DDIM K=8) at one denoising
step vs several, on CPU. Two steering families, both paired with base (episode e, chunk c always starts from the same
x_T, seeded (seed, e, c); the Avoid reset is deterministic, so episodes differ only by the policy's noise):

  gradient  OmniGuide-style guidance (adsrl/guidance.guided_ddim_sample) at the steps of a setting ("k<j>",
            "k<a>-<b>", "all"; DPPO order, 0 = noisiest), lambda bisected per (setting, target) so that the first-chunk
            executed-action change vs the unguided chunk (disp, env units) equals the target;
  select    branch-and-select at step k with N candidates: candidate 0 = the unsteered chunk from x_T, candidates
            1..N-1 re-noise the step-k input with fresh noise (adsrl/sampler.steered_ddim_sample; k=0 = fresh x_T,
            i.e. plain best-of-N); the candidate with the lowest energy on the executed chunk is executed (candidate 0
            once the energy is off). Condition name "b<k>:<N>".

Energy (mode redirect): the Avoid action is a delta of the desired end-effector xy (D3IL GymEnvWrapper: desired =
previous desired + action), so the chunk's desired positions are X_t = des + cumsum(a_t) exactly (env units).
L = 0.5 sum_t (X_t[x] - x*)^2, a lateral attractor toward the centre x* of the level-3 gap of --mode, on while the
robot is below the level-3 line (y < 0.26, before the env records the level-3 mode), off after.
Outcomes per episode: success (the env's own task: reward >= 2 = mode 5 passed and finish line), the level-1/2/3 modes
(env mode_encoding), collision, finish. Episodes end at success, collision (task reward can no longer reach 2) or 100
low-level steps (DPPO's limit).
  iselect   (exp24) iterated branch-and-select "s<k1>-<k2>-...:<n>" (Steer.iselect): select among n candidates at
            k1, then re-noise the selection again at k2, ...; one stage reproduces b<k1>:<n>.
  hybrid    (exp24) select-then-guide "h<k>x<n>@<setting>:<lam>" (Steer.hybrid): b<k>:<n>, then gradient guidance
            at the steps of <setting> on the selected candidate's path, lambda calibrated for <setting> alone.
    python scripts/exp21/avoid_guidance.py --mode 5 --settings k0 k3 all --select_ks 3 --out <dir>"""

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "exp15"))
import paths  # noqa: E402, F401
from tasks import load_policy  # noqa: E402

from adsrl.guidance import guided_ddim_sample, unnormalize_fn  # noqa: E402
from adsrl.sampler import multi_steered_ddim_sample, steered_ddim_sample  # noqa: E402

DPPO_LOG = paths.DPPO_LOG
POLICIES = ("avoid_m1", "avoid_m2", "avoid_m3")  # DPPO D3IL Avoid pretrained policies (DDIM K=8)


def norm_path(policy):
    return f"{DPPO_LOG}/d3il/{policy}/normalization.npz"
L3_Y = 0.26  # D3IL level-3 line (l3_ypos = -0.1 + 2 * 0.18)
GAP_X = {5: 0.2625, 6: 0.425, 7: 0.575, 8: 0.7375}  # centres of the level-3 gaps (corridor 0.2..0.8, obstacles r .025)
MAX_STEPS, H = 100, 4
# D3IL Avoid obstacles (gym_avoiding/envs/objects/avoiding_objects.py): cylinder centres (x, y) and radii
OBST_XY = torch.tensor([[0.5, -0.1], [0.425, 0.08], [0.575, 0.08], [0.35, 0.26], [0.5, 0.26], [0.65, 0.26]])
OBST_R = torch.tensor([0.03, 0.025, 0.025, 0.025, 0.025, 0.025])


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="avoid_m1", choices=POLICIES)
    p.add_argument("--mode", type=int, default=5, choices=sorted(GAP_X), help="level-3 gap the energy pulls toward")
    p.add_argument("--settings", nargs="*", default=[])
    p.add_argument("--targets", type=float, nargs="+", default=[0.002, 0.004, 0.008])
    p.add_argument("--select_ks", type=int, nargs="*", default=[])
    p.add_argument("--renoise_ks", type=int, nargs="*", default=[],
                   help="exp22: energy-free conditions r<k> (one candidate re-noised at k, no selection)")
    p.add_argument("--select_n", type=int, nargs="*", default=[4, 8])
    p.add_argument("--hybrid", nargs="*", default=[],
                   help="exp24 select-then-guide h<k>x<n>@<setting>, run at every --targets (lambda calibrated for "
                        "<setting> alone; add <setting> to --settings)")
    p.add_argument("--iselect", nargs="*", default=[],
                   help="exp24 iterated select conditions, e.g. s2-6:4 (select at step 2 then 6, 4 candidates each)")
    p.add_argument("--no_base", action="store_true")
    p.add_argument("--episodes", type=int, default=300)
    p.add_argument("--n_envs", type=int, default=16)
    p.add_argument("--calib_states", type=int, default=32)
    p.add_argument("--bisect_iters", type=int, default=12)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--obstacle_weight", type=float, default=0.0,
                   help="exp22: weight of an obstacle-repulsion term in the energy (0 = attractor only)")
    p.add_argument("--obstacle_margin", type=float, default=0.04,
                   help="exp22: repulsion acts within obstacle radius + margin of the desired path")
    p.add_argument("--value_ckpt", default=None,
                   help="exp26: energy = -Q(s, a) of this train_adsrl.py checkpoint's action critic (min over critics), "
                        "on every chunk; replaces the attractor / obstacle energy")
    p.add_argument("--mcq_ckpt", default=None,
                   help="exp27: energy = -(mean - beta * std) of the logits of a scripts/exp27/mc_critic.py ensemble "
                        "(Q of the base policy, fitted on its own rollouts), on every chunk")
    p.add_argument("--mcq_beta", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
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


# ---------------------------------------------------------------- env workers (D3IL Avoid through DPPO's wrapper)
def _worker(remote, norm):
    import gym
    import gym_avoiding  # noqa: F401
    from env.gym_utils.wrapper.d3il_lowdim import D3ilLowdimWrapper

    env = D3ilLowdimWrapper(gym.make("avoiding-m5", render=False).unwrapped, normalization_path=norm)
    raw = env.env

    def state():
        return dict(des=np.asarray(raw.prev_action[:2], np.float32).copy(),
                    pos=np.asarray(raw.robot.current_c_pos[:2], np.float32).copy())

    while True:
        cmd, arg = remote.recv()
        if cmd == "reset":
            obs = env.reset(options={"seed": int(arg)})["state"].astype(np.float32)
            remote.send((obs, state()))
        elif cmd == "chunk":
            n, success, collided = 0, False, False
            for a in arg:
                obs, r, _, _ = env.step(np.asarray(a, np.float64))
                n += 1
                success |= float(r) >= 2
                collided = bool(raw.collision)
                if success or collided:
                    break
            remote.send((obs["state"].astype(np.float32), state(), n, success, collided,
                         raw.mode_encoding.copy()))
        elif cmd == "close":
            remote.close()
            return


class AvoidVecEnv:
    def __init__(self, n, norm):
        ctx = mp.get_context("spawn")
        self.n, self.remotes, self.procs = n, [], []
        for _ in range(n):
            parent, child = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(child, norm), daemon=True)
            p.start()
            child.close()
            self.remotes.append(parent)
            self.procs.append(p)

    def _call(self, ids, cmd, args):
        for i, a in zip(ids, args):
            self.remotes[i].send((cmd, a))
        return [self.remotes[i].recv() for i in ids]

    def reset(self, ids, seeds):
        return self._call(ids, "reset", seeds)

    def step_chunk(self, ids, chunks):
        return self._call(ids, "chunk", chunks)

    def close(self):
        for r in self.remotes:
            r.send(("close", None))
        for p in self.procs:
            p.join(timeout=10)


# ---------------------------------------------------------------- policy, energy, samplers
def load_value_critic(ckpt):
    """exp26: the action critic of a train_adsrl.py checkpoint as q(obs (B, 4), chunk (B, H, 2) normalized) -> (B,),
    combined over critics as in the agent's backup (min). The critic's obs is [state, x_T]; x_T is dropped by its
    feature extractor (xt_inputs none / actor_noise_critic), so zeros are appended."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import train_adsrl  # noqa: F401  (puts dsrl/ and dppo/ on sys.path)
    from render_rollouts import build_agent, build_steered, run_cfg

    cfg = run_cfg(ckpt, "cpu")
    assert train_adsrl.resolve_xt_inputs(cfg.steer) != "all", "the critic must not read x_T"
    agent = build_agent(cfg, build_steered(cfg), ckpt)
    critic = agent.critic.eval()
    for p in critic.parameters():
        p.requires_grad_(False)

    def q(obs, a_model):
        o = torch.cat([obs, torch.zeros(len(obs), H * 2)], dim=1)
        return agent._combine_q(torch.cat(critic(o, a_model.reshape(len(a_model), -1)), dim=1)).reshape(-1)

    return q


class Steer:
    def __init__(self, a):
        self.model = load_policy(a.policy, 8, "cpu")[0].eval()
        self.K = int(self.model.ddim_t.shape[0])
        nz = np.load(norm_path(a.policy))
        self.unnorm = unnormalize_fn(nz["action_min"], nz["action_max"])
        self.x_star, self.alpha, self.seed = GAP_X[a.mode], a.alpha, a.seed
        self.obs_w, self.obs_margin = a.obstacle_weight, a.obstacle_margin
        self.q = load_value_critic(a.value_ckpt) if a.value_ckpt else None
        if getattr(a, "mcq_ckpt", None):  # exp27
            sys.path.insert(0, os.path.join(REPO, "scripts", "exp27"))
            from mc_critic import load as load_mcq
            assert self.q is None, "--value_ckpt and --mcq_ckpt are exclusive"
            self.q = load_mcq(a.mcq_ckpt, a.mcq_beta)

    def x_T(self, eps, chunks):
        return torch.tensor(np.stack([np.random.default_rng([self.seed, e, c]).standard_normal((H, 2))
                                      for e, c in zip(eps, chunks)]), dtype=torch.float32)

    def energy(self, a_model, des, active, obs):
        """(B,) lateral attractor on the chunk's desired x positions; des (B, 2) env units, active (B,), obs (B, 4)
        the policy's (normalized) state. exp26 (--value_ckpt): -Q(obs, chunk) instead."""
        if self.q is not None:
            return -self.q(obs, a_model) * active
        P = des[:, None, :] + torch.cumsum(self.unnorm(a_model), dim=1)  # (B, H, 2) desired path
        e = 0.5 * ((P[:, :, 0] - self.x_star) ** 2).sum(dim=1)
        if self.obs_w > 0:  # exp22: squared penetration of the path into each obstacle's radius + margin
            pen = torch.relu(OBST_R + self.obs_margin - (P[:, :, None, :] - OBST_XY).norm(dim=-1))
            e = e + self.obs_w * 0.5 * (pen ** 2).sum(dim=(1, 2))
        return e * active

    def disp(self, a1, a2):
        return (self.unnorm(a1) - self.unnorm(a2)).norm(dim=-1).mean(dim=1)

    def guided(self, obs, des, active, x_T, setting, lam):
        cond = {"state": torch.tensor(np.stack(obs))}
        s = cond["state"]
        des, act = torch.tensor(np.stack(des)), torch.tensor(active, dtype=torch.float32)
        a_g, a_u, _ = guided_ddim_sample(self.model, cond, x_T, mask_of(setting, self.K), lam, self.alpha,
                                         lambda a: self.energy(a, des, act, s))
        one = torch.ones_like(act)
        with torch.no_grad():
            return (a_g, self.disp(a_g, a_u).numpy(), self.energy(a_g, des, one, s).numpy(),
                    self.energy(a_u, des, one, s).numpy(), np.zeros(len(obs), bool))

    @torch.no_grad()
    def candidates(self, obs, des, active, x_T, k, n, eps, chunks):
        """select's draw: candidate 0 = the unsteered chunk, 1..n-1 re-noised at step k. Returns the chunks (B, n, H, 2),
        their energies (B, n), the re-noise noises w (B, n, H, 2) and the selected index (B,) (0 while inactive)."""
        B = len(obs)
        cond = {"state": torch.tensor(np.stack(obs)).repeat_interleave(n, 0)}
        w = torch.tensor(np.stack([np.random.default_rng([self.seed, e, c, 99]).standard_normal((n, H, 2))
                                   for e, c in zip(eps, chunks)]), dtype=torch.float32)
        w[:, 0] = x_T  # candidate 0: k=0 replaces x_T by w, so w = x_T reproduces the unsteered chunk
        kk = torch.full((B, n), k, dtype=torch.long)
        kk[:, 0] = 0
        acts = steered_ddim_sample(self.model, cond, x_T.repeat_interleave(n, 0), kk.flatten(), w.flatten(0, 1))
        acts = acts.view(B, n, H, 2)
        des_t = torch.tensor(np.stack(des)).repeat_interleave(n, 0)
        e = self.energy(acts.flatten(0, 1), des_t, torch.ones(B * n), cond["state"]).view(B, n).numpy()
        return acts, e, w, np.where(np.asarray(active) > 0, e.argmin(1), 0)

    @torch.no_grad()
    def select(self, obs, des, active, x_T, k, n, eps, chunks):
        acts, e, _, idx = self.candidates(obs, des, active, x_T, k, n, eps, chunks)
        sel = acts[torch.arange(len(obs)), torch.as_tensor(idx)]
        return sel, self.disp(sel, acts[:, 0]).numpy(), e[np.arange(len(obs)), idx], e[:, 0], idx > 0

    def hybrid(self, obs, des, active, x_T, k, n, setting, lam, eps, chunks):
        """exp24 select-then-guide "h<k>x<n>@<setting>:<lam>": branch-and-select b<k>:<n>, then the selected candidate's
        denoising path is re-run with gradient guidance at the steps of setting (lambda lam). With lam = 0 this is
        b<k>:<n> exactly (gate: scripts/exp24/gate_hybrid.py)."""
        acts, e, w, idx = self.candidates(obs, des, active, x_T, k, n, eps, chunks)
        B, pick = len(obs), torch.as_tensor(idx)
        rk = torch.where(pick > 0, torch.full((B,), k, dtype=torch.long), torch.full((B,), -1, dtype=torch.long))
        cond = {"state": torch.tensor(np.stack(obs))}
        des_t, act = torch.tensor(np.stack(des)), torch.tensor(active, dtype=torch.float32)
        a_g, _, _ = guided_ddim_sample(self.model, cond, x_T, mask_of(setting, self.K), lam, self.alpha,
                                       lambda a: self.energy(a, des_t, act, cond["state"]), renoise_k=rk,
                                       renoise_w=w[torch.arange(B), pick])
        with torch.no_grad():
            e_g = self.energy(a_g, des_t, torch.ones(B), cond["state"]).numpy()
            return a_g, self.disp(a_g, acts[:, 0]).numpy(), e_g, e[:, 0], idx > 0


    @torch.no_grad()
    def iselect(self, obs, des, active, x_T, ks, n, eps, chunks):
        """exp24 iterated branch-and-select "s<k1>-<k2>-...:<n>": stage s draws n candidates, candidate 0 = the current
        selection, 1..n-1 = the current selection's denoising path re-noised again at ks[s]; the lowest-energy one is
        kept. Stage 0 draws exactly b<ks[0]>:<n>'s candidates (same noise stream), so one stage reproduces it."""
        B, S = len(obs), len(ks)
        cond = {"state": torch.tensor(np.stack(obs)).repeat_interleave(n, 0)}
        des_t = torch.tensor(np.stack(des)).repeat_interleave(n, 0)
        on = np.asarray(active) > 0
        ev_k, ev_w = torch.full((B, S), -1, dtype=torch.long), torch.zeros(B, S, H, 2)
        for s, k in enumerate(ks):
            w = torch.tensor(np.stack([np.random.default_rng([self.seed, e, c, 99 - s]).standard_normal((n, H, 2))
                                       for e, c in zip(eps, chunks)]), dtype=torch.float32)
            kk, ww = ev_k[:, None].repeat(1, n, 1), ev_w[:, None].repeat(1, n, 1, 1, 1)
            kk[:, 1:, s], ww[:, 1:, s] = k, w[:, 1:]
            acts = multi_steered_ddim_sample(self.model, cond, x_T.repeat_interleave(n, 0), kk.flatten(0, 1),
                                             ww.flatten(0, 1)).view(B, n, H, 2)
            e = self.energy(acts.flatten(0, 1), des_t, torch.ones(B * n), cond["state"]).view(B, n).numpy()
            idx = np.where(on, e.argmin(1), 0)
            if s == 0:
                a_0, e_0 = acts[:, 0], e[:, 0]
            pick = torch.as_tensor(idx)
            ev_k, ev_w = kk[torch.arange(B), pick], ww[torch.arange(B), pick]
        sel = acts[torch.arange(B), pick]
        return sel, self.disp(sel, a_0).numpy(), e[np.arange(B), idx], e_0, (ev_k >= 0).any(1).numpy()

    @torch.no_grad()
    def renoise(self, obs, des, active, x_T, k, eps, chunks):
        """exp22 energy-free condition "r<k>": while active, execute one candidate re-noised at step k with fresh noise
        (no selection), i.e. the policy's own sample given the denoising path up to step k."""
        B = len(obs)
        cond = {"state": torch.tensor(np.stack(obs))}
        w = torch.tensor(np.stack([np.random.default_rng([self.seed, e, c, 99]).standard_normal((2, H, 2))[1]
                                   for e, c in zip(eps, chunks)]), dtype=torch.float32)
        on = torch.as_tensor(np.asarray(active) > 0)
        kk = torch.where(on, torch.full((B,), k, dtype=torch.long), torch.zeros(B, dtype=torch.long))
        a_r = steered_ddim_sample(self.model, cond, x_T, kk, torch.where(on[:, None, None], w, x_T))
        a_0 = steered_ddim_sample(self.model, cond, x_T, torch.zeros(B, dtype=torch.long), x_T)
        des_t, one = torch.tensor(np.stack(des)), torch.ones(B)
        return (a_r, self.disp(a_r, a_0).numpy(), self.energy(a_r, des_t, one, cond["state"]).numpy(),
                self.energy(a_0, des_t, one, cond["state"]).numpy(), on.numpy())


def sample(st, cond, obs, des, active, x_T, eps, chunks):
    if cond == "base":
        return st.guided(obs, des, active, x_T, "base", 0.0)
    name, _, val = cond.partition(":")
    if name.startswith("r"):
        return st.renoise(obs, des, active, x_T, int(name[1:]), eps, chunks)
    if name.startswith("h"):
        sel, setting = name[1:].split("@")
        k, n = sel.split("x")
        return st.hybrid(obs, des, active, x_T, int(k), int(n), setting, float(val), eps, chunks)
    if name.startswith("s"):
        return st.iselect(obs, des, active, x_T, [int(k) for k in name[1:].split("-")], int(val), eps, chunks)
    if name.startswith("b"):
        return st.select(obs, des, active, x_T, int(name[1:]), int(val), eps, chunks)
    return st.guided(obs, des, active, x_T, name, float(val))


# ---------------------------------------------------------------- stages
def calibrate(st, venv, a):
    ids = list(range(min(a.calib_states, venv.n)))
    res = venv.reset(ids, [0] * len(ids))
    obs, des = [r[0] for r in res], [r[1]["des"] for r in res]
    eps = [10**6 + i for i in range(a.calib_states)]  # calibration noises, not used by rollouts
    obs = [obs[i % len(ids)] for i in range(a.calib_states)]  # the reset is deterministic: one start state
    des = [des[i % len(ids)] for i in range(a.calib_states)]
    x_T = st.x_T(eps, [0] * len(eps))
    act = np.ones(len(eps), np.float32)
    out = {}
    for s in dict.fromkeys(a.settings + [h.split("@")[1] for h in a.hybrid]):  # hybrids reuse their setting's lambda
        out[s] = {}
        for t in a.targets:
            lo, hi = -3.0, 7.0
            for _ in range(a.bisect_iters):
                mid = (lo + hi) / 2
                _, disp, eg, eu, _ = st.guided(obs, des, act, x_T, s, 10**mid)
                lo, hi = (mid, hi) if disp.mean() < t else (lo, mid)
            ratio = float(eg.mean() / eu.mean())
            out[s][str(t)] = dict(lam=float(f"{10**mid:.3g}"), disp=float(disp.mean()), energy_ratio=ratio)
            print(f"[calib {s} {t}] lambda {10**mid:.3g} disp {disp.mean():.4f} E/E0 {ratio:.3f}", flush=True)
    return out


def timing(st, venv, a, conds):
    res = venv.reset([0], [0])
    obs, des = [res[0][0]] * venv.n, [res[0][1]["des"]] * venv.n
    eps = list(range(venv.n))
    x_T = st.x_T(eps, [0] * venv.n)
    act = np.ones(venv.n, np.float32)
    out = {}
    for c in conds:
        sample(st, c, obs, des, act, x_T, eps, [0] * venv.n)
        ts = []
        for _ in range(5):
            t0 = time.time()
            sample(st, c, obs, des, act, x_T, eps, [0] * venv.n)
            ts.append(time.time() - t0)
        out[c] = float(np.median(ts))
        print(f"[timing {c}] {out[c] * 1e3:.1f} ms per call (batch {venv.n})", flush=True)
    return out


def run_condition(st, venv, cond, a):
    queue, live, rows = list(range(a.episodes)), {}, []

    def start(i):
        e = queue.pop(0)
        obs, s = venv.reset([i], [e])[0]
        live[i] = dict(e=e, obs=obs, s=s, steps=0, chunk=0, disp=[], eg=[], eu=[], applied=[], active_chunks=0,
                       sample_s=[])

    for i in range(min(venv.n, len(queue))):
        start(i)
    while live:
        ids = sorted(live)
        eps = [live[i] for i in ids]
        act = np.array([float(st.q is not None or ep["s"]["pos"][1] < L3_Y) for ep in eps], np.float32)
        x_T = st.x_T([ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        t0 = time.time()
        a_sel, disp, eg, eu, applied = sample(st, cond, [ep["obs"] for ep in eps], [ep["s"]["des"] for ep in eps],
                                              act, x_T, [ep["e"] for ep in eps], [ep["chunk"] for ep in eps])
        call_s = time.time() - t0
        res = venv.step_chunk(ids, list(a_sel.numpy()))
        for j, (i, ep) in enumerate(zip(ids, eps)):
            obs, s, n, success, collided, modes = res[j]
            ep["disp"].append(float(disp[j]))
            ep["sample_s"].append(call_s)
            if act[j]:
                ep["active_chunks"] += 1
                ep["eg"].append(float(eg[j]))
                ep["eu"].append(float(eu[j]))
                ep["applied"].append(float(applied[j]))
            ep["obs"], ep["s"], ep["steps"], ep["chunk"] = obs, s, ep["steps"] + n, ep["chunk"] + 1
            if success or collided or ep["steps"] >= MAX_STEPS:
                m = lambda x: float(np.mean(x)) if x else float("nan")  # noqa: E731
                lvl = lambda lo, hi: int(np.argmax(modes[lo:hi])) + lo if modes[lo:hi].any() else -1  # noqa: E731
                rows.append(dict(condition=cond, episode=ep["e"], success=int(success), collided=int(collided),
                                 finished=int(float(s["pos"][1]) > 0.4), mode_l1=lvl(0, 2), mode_l2=lvl(2, 5),
                                 mode_l3=lvl(5, 9), target_mode=int(a.mode == lvl(5, 9)), steps=ep["steps"],
                                 active_chunks=ep["active_chunks"], disp=m(ep["disp"]), applied=m(ep["applied"]),
                                 energy_guided=m(ep["eg"]), energy_unguided=m(ep["eu"]), sample_s=m(ep["sample_s"])))
                del live[i]
                if queue:
                    start(i)
    return rows


def main():
    a = parse()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    st = Steer(a)
    venv = AvoidVecEnv(a.n_envs, norm_path(a.policy))
    cp, tp = os.path.join(a.out, "calib.json"), os.path.join(a.out, "timing.json")
    if not os.path.exists(cp):
        json.dump(calibrate(st, venv, a), open(cp, "w"), indent=1)
    calib = json.load(open(cp))
    conds = ([] if a.no_base else ["base"]) + [f"r{k}" for k in a.renoise_ks] + [
        f"b{k}:{n}" for n in a.select_n for k in a.select_ks] + a.iselect + [
        f"{s}:{calib[s][str(t)]['lam']:g}" for t in a.targets for s in a.settings] + [
        f"{h}:{calib[h.split('@')[1]][str(t)]['lam']:g}" for t in a.targets for h in a.hybrid]
    if not os.path.exists(tp):
        tconds = (["base"] + [f"b{k}:{n}" for n in a.select_n for k in a.select_ks] + a.iselect
                  + [f"{s}:1" for s in a.settings] + [f"{h}:1" for h in a.hybrid])
        json.dump(timing(st, venv, a, tconds), open(tp, "w"), indent=1)
    path = os.path.join(a.out, "episodes.csv")
    done = {r["condition"] for r in csv.DictReader(open(path))} if os.path.exists(path) else set()
    for cond in conds:
        if cond in done:
            continue
        t0 = time.time()
        rows = run_condition(st, venv, cond, a)
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new:
                w.writeheader()
            w.writerows(rows)
        m = lambda k: np.nanmean([r[k] for r in rows])  # noqa: E731
        l3 = np.bincount([r["mode_l3"] + 1 for r in rows], minlength=10)[1:]
        print(f"[{cond}] success {m('success'):.3f} target_mode {m('target_mode'):.3f} collided {m('collided'):.3f} "
              f"l3 modes 5-8 {l3[5:9].tolist()} disp {m('disp'):.4f} ({len(rows)} eps, {time.time() - t0:.0f}s)",
              flush=True)
    venv.close()


if __name__ == "__main__":
    main()
