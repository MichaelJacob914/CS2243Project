"""exp24 gate: select-then-guide (avoid_guidance.py "h<k>x<n>@<setting>:<lam>") on D3IL Avoid. On the Avoid start state
with a batch of episode noises, checks that
(1) guided_ddim_sample with renoise_k = -1 everywhere reproduces it without the event (guided and unguided outputs);
(2) guided_ddim_sample at lambda 0 with a re-noise event at k reproduces steered_ddim_sample at k;
(3) the hybrid at lambda 0 executes exactly b<k>:<n>'s chunk;
(4) at the calibrated lambda the guided step lowers the selected chunk's energy, and times the hybrid vs b<k>:<n>.
    python scripts/exp24/gate_hybrid.py --policy avoid_m3 --mode 8"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp21"))
import avoid_guidance as ag  # noqa: E402

from adsrl.guidance import guided_ddim_sample  # noqa: E402
from adsrl.sampler import steered_ddim_sample  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--policy", default="avoid_m3", choices=ag.POLICIES)
    p.add_argument("--mode", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lam", type=float, default=1310.0,
                   help="guidance strength for check (4) (m3 g8 k7 calibration at disp .004)")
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
    des_t, act_t = torch.tensor(np.stack(des)), torch.ones(B)
    energy = lambda x: st.energy(x, des_t, act_t)  # noqa: E731
    mask = ag.mask_of("k7", st.K)
    g0, u0, _ = guided_ddim_sample(st.model, cond, x_T, mask, a.lam, 1.0, energy)
    g1, u1, _ = guided_ddim_sample(st.model, cond, x_T, mask, a.lam, 1.0, energy,
                                   renoise_k=torch.full((B,), -1), renoise_w=torch.randn_like(x_T))
    print(f"[gate] (1) no-event guided max |diff| {float((g0 - g1).abs().max()):.2e}, unguided "
          f"{float((u0 - u1).abs().max()):.2e}", flush=True)
    w = torch.randn_like(x_T)
    worst = 0.0
    for k in range(st.K):
        with torch.no_grad():
            ref = steered_ddim_sample(st.model, cond, x_T, torch.full((B,), k), w)
        g, u, _ = guided_ddim_sample(st.model, cond, x_T, mask, 0.0, 1.0, energy, renoise_k=torch.full((B,), k),
                                     renoise_w=w)
        worst = max(worst, float((g - ref).abs().max()), float((u - ref).abs().max()))
    print(f"[gate] (2) lambda-0 guided + event vs steered max |diff| over k = {worst:.2e}", flush=True)
    for k in (0, 3, 6):
        b = st.select(obs, des, act, x_T, k, 8, eps, chunks)
        h = st.hybrid(obs, des, act, x_T, k, 8, "k7", 0.0, eps, chunks)
        print(f"[gate] (3) h{k}x8@k7:0 vs b{k}:8 max |diff| {float((b[0] - h[0]).abs().max()):.2e}", flush=True)
    for k in (2, 5):
        b = st.select(obs, des, act, x_T, k, 8, eps, chunks)
        h = st.hybrid(obs, des, act, x_T, k, 8, "k7", a.lam, eps, chunks)
        t0 = time.time()
        st.hybrid(obs, des, act, x_T, k, 8, "k7", a.lam, eps, chunks)
        th = time.time() - t0
        t0 = time.time()
        st.select(obs, des, act, x_T, k, 8, eps, chunks)
        tb = time.time() - t0
        print(f"[gate] (4) k{k} N8 lambda {a.lam:g}: selected E/E0 {b[2].mean() / b[3].mean():.3f} -> guided "
              f"{h[2].mean() / h[3].mean():.3f}; lower for {np.mean(h[2] <= b[2] + 1e-9):.2f} of states; "
              f"time {th * 1e3:.0f} ms vs select {tb * 1e3:.0f} ms (batch {B})", flush=True)


if __name__ == "__main__":
    main()
