"""exp24 gate: iterated branch-and-select on D3IL Avoid (avoid_guidance.py "s<k1>-<k2>:<n>"). On the Avoid start state
with a batch of episode noises, checks that
(1) multi_steered_ddim_sample with one event reproduces steered_ddim_sample at every step k (max |diff|);
(2) a one-stage s<k>:<n> selects exactly the chunk of b<k>:<n>;
(3) a later stage never raises the selected energy (stage s+1's candidate 0 is stage s's selection);
and times b<k>:<n> against two-stage selects.
    python scripts/exp24/gate_iselect.py --policy avoid_m1 --mode 5"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp21"))
import avoid_guidance as ag  # noqa: E402

from adsrl.sampler import multi_steered_ddim_sample, steered_ddim_sample  # noqa: E402


def timed(f):
    f()
    t0 = time.time()
    for _ in range(3):
        out = f()
    return out, (time.time() - t0) / 3


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="avoid_m1", choices=ag.POLICIES)
    p.add_argument("--mode", type=int, default=5)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()
    torch.set_num_threads(1)
    st = ag.Steer(argparse.Namespace(policy=a.policy, mode=a.mode, alpha=1.0, seed=0, obstacle_weight=0.0,
                                     obstacle_margin=0.04))
    venv = ag.AvoidVecEnv(1, ag.norm_path(a.policy))
    obs0, s0 = venv.reset([0], [0])[0]
    venv.close()
    B = a.batch
    obs, des, act = [obs0] * B, [s0["des"]] * B, np.ones(B, np.float32)
    eps, chunks = list(range(B)), [0] * B
    x_T = st.x_T(eps, chunks)
    cond = {"state": torch.tensor(np.stack(obs))}
    w = torch.randn_like(x_T)
    with torch.no_grad():
        worst = max(float((steered_ddim_sample(st.model, cond, x_T, torch.full((B,), k), w)
                           - multi_steered_ddim_sample(st.model, cond, x_T, torch.full((B, 1), k), w[:, None])
                           ).abs().max()) for k in range(st.K))
    print(f"[gate] K={st.K} (1) one-event multi vs steered max |diff| over k = {worst:.2e}", flush=True)
    for k in (0, st.K // 2, st.K - 1):
        b = st.select(obs, des, act, x_T, k, 8, eps, chunks)
        s = st.iselect(obs, des, act, x_T, [k], 8, eps, chunks)
        print(f"[gate] (2) s{k}:8 vs b{k}:8 max |diff| {float((b[0] - s[0]).abs().max()):.2e}, "
              f"energy diff {np.abs(b[2] - s[2]).max():.2e}", flush=True)
    for ks in ([1, 5], [2, 6], [3, 6], [1, 3, 6]):
        one = st.iselect(obs, des, act, x_T, ks[:1], 4, eps, chunks)
        many = st.iselect(obs, des, act, x_T, ks, 4, eps, chunks)
        print(f"[gate] (3) s{'-'.join(map(str, ks))}:4 E/E0 {many[2].mean() / many[3].mean():.3f} vs first stage "
              f"{one[2].mean() / one[3].mean():.3f}; never higher {bool((many[2] <= one[2] + 1e-6).all())}; "
              f"applied {many[4].mean():.2f}", flush=True)
    for name, f in [("b2:4", lambda: st.select(obs, des, act, x_T, 2, 4, eps, chunks)),
                    ("b2:8", lambda: st.select(obs, des, act, x_T, 2, 8, eps, chunks)),
                    ("s2-6:4", lambda: st.iselect(obs, des, act, x_T, [2, 6], 4, eps, chunks)),
                    ("s1-3-6:4", lambda: st.iselect(obs, des, act, x_T, [1, 3, 6], 4, eps, chunks))]:
        print(f"[gate] (4) {name} {timed(f)[1] * 1e3:.1f} ms per call (batch {B})", flush=True)


if __name__ == "__main__":
    main()
