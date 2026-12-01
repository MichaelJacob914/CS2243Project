"""Stage 1 screen (no RL): what does random steering noise of scale c at step k do to the action?

The step k runs from 0 (DSRL) through the chain to K (an additive residual on the final action). For each
(k, c) cell this measures, with the frozen base policy only:

  part "state" (no simulator; N dataset states, one x_T per state, n_w noises per state):
    spread    mean per-dim std of the final action over the noises (control over the action)
    shift     mean L2 distance of the steered chunk to the unsteered chunk a_base(s, x_T)
    nn_ratio  median distance from a steered chunk to its nearest neighbour among n_ref base-policy samples
              at the same state, divided by the median nearest-neighbour distance among those samples
    out_frac  share of steered chunks further from every base sample than 95% of base samples are from
              each other, i.e. chunks the base policy would (almost) never produce at that state
  part "rollout" (simulator; fresh noise every chunk, AdsrlCallback.evaluate protocol):
    success   task success when every chunk is steered with random noise of that scale at that step
    shift     mean L2 distance to the unsteered chunk along those rollouts

Noise is w = c * clip(N(0, 1), -1, 1), the box an agent's tanh output lives in, scaled by c (steer.w_scale).
`amp` = c * injection_gain(k) is the size of the perturbation as it enters the sample, comparable across k.

    python scripts/chain/screen_reach.py --task can --out_dir results/chain/s1_screen
    python scripts/chain/screen_reach.py --task transport --parts state      # no simulator needed

Needs a GPU node for the rollout part (robosuite uses EGL). Rows are appended to
<out_dir>/<task>_state.csv and <out_dir>/<task>_rollout.csv; finished rollout cells are skipped on rerun.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from adsrl.sampler import injection_gain, num_ddim_steps, steered_ddim_sample, steered_ddim_sample_multi  # noqa: E402

C_GRID = [0.5, 1.0, 2.0, 4.0, 8.0]  # noise scale at steps k < K
BETA_GRID = [0.0125, 0.025, 0.05, 0.1, 0.2, 0.4]  # residual size at k = K (normalized action units)
C_ROLLOUT = [1.0, 2.0, 4.0]
BETA_ROLLOUT = [0.05, 0.1, 0.2]


def k_grid(K: int):
    """Steps to screen: early, middle, late, the last in-chain step, and K (residual)."""
    if K <= 10:
        ks = [0, 1, 2, K // 2, K - 2, K - 1]
    else:
        ks = [0, 3, 5, 8, 11, 14, 17, K - 1]
    return sorted(set(ks)) + [K]


def box_noise(shape, gen, device):
    return torch.randn(shape, generator=gen).clamp_(-1.0, 1.0).to(device)


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


@torch.no_grad()
def nn_dist(a, ref):
    """a (S, n, D), ref (S, r, D) -> distance of each a to its nearest ref at the same state, (S, n)."""
    return torch.cdist(a, ref).min(dim=-1).values


@torch.no_grad()
def state_part(model, states, n_w, n_ref, seed, out_csv, task, per_call=4096):
    device = model.ddim_alphas.device
    K = num_ddim_steps(model)
    H, A = model.horizon_steps, model.action_dim
    gen = torch.Generator().manual_seed(seed)
    S = len(states)
    s_all = torch.as_tensor(states, device=device)
    xT_all = torch.randn(S, H, A, generator=gen).to(device)
    u_all = box_noise((S, n_w, H, A), gen, device)

    def decode(s, x_T, k, w):  # chunked over the batch
        outs = []
        for i in range(0, len(s), per_call):
            sl = slice(i, i + per_call)
            ks = torch.full((len(s[sl]), 1), k, dtype=torch.long)
            outs.append(steered_ddim_sample_multi(model, {"state": s[sl]}, x_T[sl], ks, w[sl][:, None]))
        return torch.cat(outs)

    # reference cloud: n_ref unsteered base samples per state (fresh x_T each)
    s_ref = s_all.repeat_interleave(n_ref, 0)
    xT_ref = torch.randn(S * n_ref, H, A, generator=gen).to(device)
    ref = torch.cat([steered_ddim_sample(model, {"state": s_ref[i : i + per_call]}, xT_ref[i : i + per_call], 0,
                                         xT_ref[i : i + per_call]) for i in range(0, S * n_ref, per_call)])
    ref = ref.view(S, n_ref, H * A)
    d_rr = torch.cdist(ref, ref)
    d_rr.diagonal(dim1=1, dim2=2).fill_(float("inf"))
    loo = d_rr.min(dim=-1).values  # (S, n_ref): each base sample's distance to its nearest other base sample
    loo_med = loo.median(dim=1).values.clamp_min(1e-8)  # (S,)
    loo_q95 = loo.quantile(0.95, dim=1)  # (S,)
    base = steered_ddim_sample(model, {"state": s_all}, xT_all, 0, xT_all).view(S, 1, H * A)

    s_rep = s_all.repeat_interleave(n_w, 0)
    xT_rep = xT_all.repeat_interleave(n_w, 0)
    for k in k_grid(K):
        gain = injection_gain(model, k)
        for c in BETA_GRID if k == K else C_GRID:
            a = decode(s_rep, xT_rep, k, (c * u_all).view(S * n_w, H, A)).view(S, n_w, H * A)
            d = nn_dist(a, ref)
            row = {
                "task": task, "K": K, "k": k, "c": c, "amp": round(c * gain, 6),
                "spread": float(a.view(S, n_w, H, A).std(dim=1).mean()),
                "shift": float((a - base).norm(dim=-1).mean()),
                "nn_ratio": float((d / loo_med[:, None]).median()),
                "out_frac": float((d > loo_q95[:, None]).float().mean()),
                "base_nn_median": float(loo_med.median()),
                "n_states": S, "n_w": n_w, "n_ref": n_ref,
            }  # fmt: skip
            append_row(out_csv, row)
            print("SCREEN_STATE", row, flush=True)


class NoiseAgent:
    """Stand-in agent for AdsrlCallback.evaluate: steers every chunk with w = c * clip(N(0,1)) at step k
    (mode box), with fresh N(0, I) at step k (mode gauss; at k=0 this is the base policy), or not at all."""

    def __init__(self, steered, k, c, mode, seed):
        self.steered, self.k, self.c, self.mode = steered, int(k), float(c), mode
        self.gen = torch.Generator().manual_seed(seed)
        self.last_k, self.last_w, self.last_probs = self.k, None, None

    def predict_diffused(self, obs, deterministic=True):
        B, D = len(obs), self.steered.horizon * self.steered.act_dim
        w = torch.randn((B, 1, D), generator=self.gen)
        if self.mode == "box":
            w = w.clamp_(-1.0, 1.0)
        a = self.steered.call_multi(obs, [self.k], w, scales=[self.c])
        self.last_w = (self.c * w[:, 0]).numpy()
        return a.reshape(B, -1).cpu().numpy(), None


def rollout_part(task, n_episodes, n_envs, seed, device, out_csv, ddim_steps=None):
    import base_eval  # noqa: F401  (imports train_adsrl, which puts dsrl/ and dppo/ on sys.path)
    import hydra
    from base_eval import load_cfg, train_adsrl
    from omegaconf import OmegaConf

    from adsrl.base_policy import SteeredBasePolicy
    from adsrl.env import XTAugmentWrapper

    logdir = os.path.join(os.path.dirname(os.path.abspath(out_csv)), "logdirs", task)
    os.makedirs(logdir, exist_ok=True)
    cfg = load_cfg(task, ddim_steps, n_envs, n_episodes, logdir, seed)
    cfg.device = cfg.model.device = device
    base_model = hydra.utils.instantiate(OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))).eval()
    steered = SteeredBasePolicy(base_model, cfg.obs_dim, cfg.act_steps, cfg.action_dim)
    K = steered.K

    from env_utils import ActionChunkWrapper, ObservationWrapperRobomimic, make_robomimic_env
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.vec_env import SubprocVecEnv

    def make_env():
        env = make_robomimic_env(
            env=cfg.env_name, normalization_path=cfg.normalization_path,
            low_dim_keys=cfg.env.wrappers.robomimic_lowdim.low_dim_keys, dppo_path=cfg.dppo_path,
        )  # fmt: skip
        env = ObservationWrapperRobomimic(env, reward_offset=cfg.env.reward_offset)
        return ActionChunkWrapper(env, cfg, max_episode_steps=cfg.env.max_episode_steps)

    eval_env = XTAugmentWrapper(make_vec_env(make_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv), cfg.act_steps, cfg.action_dim)
    norm = np.load(cfg.normalization_path)
    cb = train_adsrl.AdsrlCallback(cfg, eval_env, steered, norm["obs_min"], norm["obs_max"], None)

    cells = [(0, 1.0, "gauss")]  # the base policy itself, as the reference
    for k in k_grid(K):
        cells += [(k, c, "box") for c in (BETA_ROLLOUT if k == K else C_ROLLOUT)]
    done = set()
    if os.path.exists(out_csv):
        done = {(int(r["k"]), float(r["c"]), r["mode"]) for r in csv.DictReader(open(out_csv))}
    for k, c, mode in cells:
        if (k, c, mode) in done:
            continue
        eval_env.seed(seed + 1000)
        cb.model = NoiseAgent(steered, k, c, mode, seed=seed * 1000 + 17 * k + int(100 * c))
        t1 = time.time()
        res = cb.evaluate(deterministic=True, dump=False)
        s = float(res["success"])
        row = {"task": task, "K": K, "k": k, "c": c, "mode": mode, "amp": round(c * injection_gain(base_model, k), 6),
               "success": s, "se": float(np.sqrt(s * (1 - s) / n_episodes)), "n": n_episodes,
               "shift": float(res["mean_a_minus_base"]), "eval_s": round(time.time() - t1, 1)}  # fmt: skip
        append_row(out_csv, row)
        print("SCREEN_ROLLOUT", row, flush=True)
    eval_env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["can", "square", "transport"])
    p.add_argument("--parts", nargs="+", default=["state", "rollout"], choices=["state", "rollout"])
    p.add_argument("--n_states", type=int, default=300)
    p.add_argument("--n_w", type=int, default=32)
    p.add_argument("--n_ref", type=int, default=64)
    p.add_argument("--n_episodes", type=int, default=100)
    p.add_argument("--n_envs", type=int, default=25)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_dir", default=os.path.join(ROOT, "results", "chain", "s1_screen"))
    args = p.parse_args()
    assert args.n_episodes % args.n_envs == 0, "n_episodes must be a multiple of n_envs"
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    if "state" in args.parts:
        from authority import dataset_states

        from adsrl.model_utils import build_model
        from omegaconf import OmegaConf

        cfg = OmegaConf.load(os.path.join(ROOT, "cfg", "adsrl", f"{args.task}.yaml"))  # the K used in training
        model = build_model(cfg, device=args.device)
        states = dataset_states(cfg, args.n_states, np.random.default_rng(args.seed))
        out_csv = os.path.join(args.out_dir, f"{args.task}_state.csv")
        if os.path.exists(out_csv):
            os.remove(out_csv)  # the state part is cheap and is always recomputed as a whole
        t0 = time.time()
        state_part(model, states, args.n_w, args.n_ref, args.seed, out_csv, args.task)
        print(f"state part: {time.time() - t0:.1f}s", flush=True)
        del model
    if "rollout" in args.parts:
        rollout_part(args.task, args.n_episodes, args.n_envs, args.seed, args.device,
                     os.path.join(args.out_dir, f"{args.task}_rollout.csv"))
    print("SCREEN_DONE", args.task, flush=True)


if __name__ == "__main__":
    main()
