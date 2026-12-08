"""exp23 gate: branch-and-select in robomimic_guidance.py. Checks on real reset states of --task that (1) candidate 0 of
steered_ddim_sample (k=0, w=x_T) reproduces the unguided chunk of guided_ddim_sample (the exp20 base) exactly, and
(2) the selected candidate's energy is never above candidate 0's on active states.
    python scripts/exp23/gate_select.py --task can --gate <exp20 gate dir>"""

import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp19"))
from robomimic_guidance import Guide  # noqa: E402

from adsrl.guidance_env import GuideVecEnv  # noqa: E402
from adsrl.sampler import steered_ddim_sample  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--gate", required=True)
    p.add_argument("--n_envs", type=int, default=4)
    a = p.parse_args()
    ns = argparse.Namespace(task=a.task, gate=a.gate, alpha=1.0, seed=0)
    g = Guide(ns)
    venv = GuideVecEnv(a.task, a.n_envs)
    ids = list(range(a.n_envs))
    res = venv.reset(ids, [1000 + i for i in ids])
    obs, pos = [r[0] for r in res], [r[1] for r in res]
    act = np.ones((len(ids), len(g.spec["arms"])), np.float32)
    x_T = g.x_T(0, ids, [0] * len(ids))
    a_base = g(obs, pos, act, x_T, "base", 0.0)[0]
    with torch.no_grad():
        c0 = steered_ddim_sample(g.model, {"state": torch.tensor(np.stack(obs))}, x_T,
                                 torch.zeros(len(ids), dtype=torch.long), x_T).numpy()
    print(f"[gate {a.task}] K={g.K} H={g.H} candidate-0 vs base max |diff| = {np.abs(c0 - a_base).max():.2e}")
    for k in sorted({0, g.K // 2, g.K - 1}):
        for n in (2, 8):
            _, disp, e_sel, e0, applied = g.select(obs, pos, act, x_T, k, n, ids, [0] * len(ids))
            print(f"[gate {a.task}] b{k}:{n} disp {disp.mean():.4f} E_sel/E_0 {e_sel.mean() / e0.mean():.3f} "
                  f"applied {applied.mean():.2f} sel<=cand0 {bool((e_sel <= e0 + 1e-6).all())}")
    venv.close()


if __name__ == "__main__":
    main()
