"""exp26 gate: the -Q(s, a) energy of avoid_guidance.py (--value_ckpt) scores exactly the chunks DSRL's critic was
trained on.

1. Action convention: avoid_guidance's frozen policy (exp15 load_policy, DDIM 8) and the checkpoint's own steered
   sampler (render_rollouts.build_steered) give the same chunk for the same (state, x_T, k, w).
2. Critic: Steer.energy(...) == -(agent critic, min over critics, as adsrl/best_of_n.agent_fns) on [state, x_T].
3. Sanity: Q of the unsteered chunk vs Q of chunks re-noised at k0 / k4 / k7, and the energy's gradient is finite.
States: the deterministic Avoid reset, then 24 chunks of the unsteered policy for 16 episode seeds.
    python scripts/exp26/gate_value_energy.py --ckpt .../checkpoint/final.pt --policy avoid_m1"""
import argparse
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts", "exp21"))
sys.path.insert(0, os.path.join(REPO, "scripts"))
import avoid_guidance as ag  # noqa: E402

from adsrl.best_of_n import agent_fns  # noqa: E402
from adsrl.sampler import steered_ddim_sample  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--policy", default="avoid_m1")
    a = p.parse_args()
    torch.manual_seed(0)
    st = ag.Steer(argparse.Namespace(policy=a.policy, mode=5, alpha=1.0, seed=0, obstacle_weight=0.0,
                                     obstacle_margin=0.04, value_ckpt=a.ckpt))
    from render_rollouts import build_agent, build_steered, run_cfg

    cfg = run_cfg(a.ckpt, "cpu")
    steered = build_steered(cfg)
    agent = build_agent(cfg, steered, a.ckpt)
    _, q_fn = agent_fns(agent, steered)

    # states along unsteered rollouts
    venv = ag.AvoidVecEnv(16, ag.norm_path(a.policy))
    res = venv.reset(list(range(16)), list(range(16)))
    obs = [r[0] for r in res]
    states = []
    for c in range(6):
        x_T = st.x_T(list(range(16)), [c] * 16)
        with torch.no_grad():
            act = steered_ddim_sample(st.model, {"state": torch.tensor(np.stack(obs))}, x_T,
                                      torch.zeros(16, dtype=torch.long), x_T)
        states.append(np.stack(obs))
        out = venv.step_chunk(list(range(16)), list(act.numpy()))
        obs = [o[0] for o in out]
    venv.close()
    S = torch.tensor(np.concatenate(states))  # (96, 4)
    B, H = len(S), ag.H
    x_T = torch.randn(B, H, 2)
    worst_a, worst_q = 0.0, 0.0
    for k in (0, 3, 6):
        w = torch.randn(B, H, 2)
        kk = torch.full((B,), k, dtype=torch.long)
        with torch.no_grad():
            a_ours = steered_ddim_sample(st.model, {"state": S}, x_T, kk, w)
            obs_aug = torch.cat([S, x_T.reshape(B, -1)], dim=1)
            a_dsrl = steered(obs_aug, kk, w)
            e = st.energy(a_ours, None, torch.ones(B), S)
            q_ref = q_fn(obs_aug, a_dsrl.reshape(B, -1))
        worst_a = max(worst_a, float((a_ours - a_dsrl).abs().max()))
        worst_q = max(worst_q, float((e + q_ref).abs().max() / q_ref.abs().max()))
        print(f"k{k}: max |chunk ours - chunk DSRL| {float((a_ours - a_dsrl).abs().max()):.2e}; "
              f"max rel |E + Q| {float((e + q_ref).abs().max() / q_ref.abs().max()):.2e}; "
              f"Q mean {float(q_ref.mean()):.3f} sd {float(q_ref.std()):.3f}")
    with torch.no_grad():
        a0 = steered_ddim_sample(st.model, {"state": S}, x_T, torch.zeros(B, dtype=torch.long), x_T)
        q0 = -st.energy(a0, None, torch.ones(B), S)
        for k in (0, 4, 7):
            qs = torch.stack([-st.energy(steered_ddim_sample(st.model, {"state": S}, x_T, torch.full((B,), k),
                                                             torch.randn(B, H, 2)), None, torch.ones(B), S)
                              for _ in range(16)], 1)
            print(f"re-noised at k{k}, 16 draws: Q spread within state (sd) {float(qs.std(1).mean()):.4f}; "
                  f"max-of-16 minus unsteered {float((qs.max(1).values - q0).mean()):.4f}")
    a_req = a0.clone().requires_grad_(True)
    g = torch.autograd.grad(st.energy(a_req, None, torch.ones(B), S).sum(), a_req)[0]
    print(f"energy gradient: finite {bool(torch.isfinite(g).all())}, mean |g| {float(g.abs().mean()):.4f}")
    ok = worst_a < 1e-5 and worst_q < 1e-5 and bool(torch.isfinite(g).all())
    print("GATE PASSED" if ok else f"GATE FAILED (chunk {worst_a:.2e}, Q {worst_q:.2e})")


if __name__ == "__main__":
    main()
