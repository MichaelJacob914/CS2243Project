"""Hard-task screen: base success of Diffusion Policy (Chi et al.) low-dim robomimic checkpoints under the sampler we
would steer (deterministic DDIM-K with fresh x_T per chunk, dp_adapter's DPPO wrapper), in the exact env the RL uses
(adsrl/dp_robomimic.py: DP's create_env + RobomimicLowdimWrapper, obs keys, n_obs_steps, n_action_steps,
max_steps, abs_action from the checkpoint cfg). DP's own RobomimicLowdimRunner is not used: its vendored
AsyncVectorEnv fails with the installed gym (shared-memory space error). Random initial states, seeded.
Writes <out>/<name>_K<K>.json.

    python scripts/exp15/dp_base_success.py --names tool_hang_ph_cnn transport_mh_cnn --K 8 20 --n_test 50 --out <dir>
Unstated choice: n_test=50 per (checkpoint, K) instead of DP's 50 test + train inits; one seed of x_T draws.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import paths  # noqa: F401  (sys.path: repo, exp14, DPPO)
import dp_adapter as D  # noqa: E402
import windows as W  # noqa: E402  exp14
from adsrl import dp_robomimic as R  # noqa: E402
from stable_baselines3.common.vec_env import SubprocVecEnv  # noqa: E402


class Shim:
    """DP BaseLowdimPolicy interface over the DPPO DDIM-K wrapper."""

    def __init__(self, model, info, n_action_steps, seed):
        self.m, self.info, self.na = model, info, n_action_steps
        self.device, self.dtype = next(model.parameters()).device, torch.float32
        n = info["norm"]
        self.osc, self.oof = n["obs.scale"].to(self.device), n["obs.offset"].to(self.device)
        self.asc, self.aof = n["action.scale"].to(self.device), n["action.offset"].to(self.device)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

    def reset(self):
        pass

    @torch.no_grad()
    def predict_action(self, obs_dict):
        To = self.info["To"]
        o = obs_dict["obs"][:, :To].to(self.device, torch.float32)
        s = (o * self.osc + self.oof).reshape(len(o), -1)
        xT = torch.randn((len(o), self.m.horizon_steps, self.m.action_dim), device=self.device, generator=self.gen)
        a = W.ddim_sample(self.m, {"state": s}, xT)
        a = (a - self.aof) / self.asc
        return {"action": a[:, To - 1: To - 1 + self.na]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--K", nargs="+", type=int, default=[20])
    ap.add_argument("--n_test", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for name in a.names:
        for K in a.K:
            path = f"{a.out}/{name}_K{K}.json"
            if os.path.exists(path):
                continue
            t0 = time.time()
            model, info = D.load(name, K, dev)
            ei = R.load_info(name)
            venv = SubprocVecEnv([R.make_dp_env_fn(ei, 1.0)] * a.n_test)
            venv.seed(1000)
            obs = venv.reset()
            gen = torch.Generator(device=dev).manual_seed(1)
            n_chunks = -(-ei["max_steps"] // ei["n_action_steps"])
            succ = np.zeros(a.n_test, bool)
            for _ in range(n_chunks):
                xT = torch.randn((a.n_test, model.horizon_steps, model.action_dim), device=dev, generator=gen)
                with torch.no_grad():
                    act = W.ddim_sample(model, {"state": torch.as_tensor(obs, device=dev)}, xT)
                obs, _, done, infos = venv.step(act.reshape(a.n_test, -1).cpu().numpy())
                succ |= np.array([i["chunk_success"] for i in infos])
            venv.close()
            res = {"name": name, "K": K, "n": a.n_test, "success": float(succ.mean()), "max_steps": ei["max_steps"],
                   "n_obs_steps": ei["To"], "n_action_steps": ei["n_action_steps"], "abs_action": ei["abs_action"],
                   "sec": time.time() - t0}
            json.dump(res, open(path, "w"), indent=1)
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
