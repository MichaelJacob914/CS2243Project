"""exp20 gate for adsrl/guidance.py on robomimic DPPO policies, per task:
  1. simulator keys: the arms' end-effector and target keys exist;
  2. parity: guide mask all false gives steered_ddim_sample's unsteered action (k = 0, w = x_T), both returned paths;
  3. energy: guided energy falls with lambda at the last step and at every step;
  4. kinematics: integrated nominal OSC deltas (0.05 m per unit action) vs realized end-effector motion per chunk of
     base rollouts -> fitted pos_scale = 0.05 * realized / predicted (median over arms and chunks), and direction cosine;
  5. timing: one guided call (all steps / last step / none) at batch 1 and 64, on CPU and (if present) GPU.
Writes <out>/gate_<task>.json (pos_scale is read by robomimic_guidance.py).
    python scripts/exp19/robomimic_gate.py --tasks can square transport td20 --out <dir>"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "exp15"))
import paths  # noqa: E402, F401  (sys.path for adsrl, dsrl, dppo)
from tasks import load_policy  # noqa: E402

from adsrl.guidance import attractor_energy, guided_ddim_sample, unnormalize_fn  # noqa: E402
from adsrl.guidance_env import GUIDE_TASKS, GuideVecEnv, normalization  # noqa: E402
from adsrl.sampler import steered_ddim_sample  # noqa: E402

NOMINAL = 0.05


def energy_for(spec, unnorm, pos, pos_scale, device):
    eef = torch.tensor(np.stack([[p[e] for e, _, _ in spec["arms"]] for p in pos]), device=device)
    tgt = torch.tensor(np.stack([[p[t] for _, t, _ in spec["arms"]] for p in pos]), device=device)
    act = torch.ones(eef.shape[:2], device=device)
    dims = [d for _, _, d in spec["arms"]]
    return lambda a: attractor_energy(a, unnorm, eef, tgt, act, dims, pos_scale)


def gate(task, out, n_env, device):
    spec = GUIDE_TASKS[task]
    model, _ = load_policy(spec["policy"], spec["K"], device)
    model.eval()
    K, H = spec["K"], spec["H"]
    nz = normalization(spec["env"])
    unnorm = unnormalize_fn(nz["action_min"], nz["action_max"])
    venv = GuideVecEnv(task, n_env)
    keys = venv.keys()
    missing = [k for arm in spec["arms"] for k in arm[:2] if k not in keys]
    print(f"[{task}] K={K} H={H} sim keys ok: {not missing} {missing or ''}", flush=True)
    assert not missing, keys
    res = venv.reset(list(range(n_env)), list(range(n_env)))
    obs = torch.tensor(np.stack([r[0] for r in res]), device=device)
    pos = [r[1] for r in res]
    A = model.action_dim
    x_T = torch.randn((n_env, H, A), generator=torch.Generator().manual_seed(0)).to(device)
    cond = {"state": obs}
    with torch.no_grad():
        ref = steered_ddim_sample(model, cond, x_T, 0, x_T)
    E = energy_for(spec, unnorm, pos, NOMINAL * 0.5, device)
    a_g, a_u, _ = guided_ddim_sample(model, cond, x_T, np.zeros(K, bool), 1.0, 1.0, E)
    par = dict(guided_vs_ref=float((a_g - ref).abs().max()), unguided_vs_ref=float((a_u - ref).abs().max()))
    print(f"[{task}] parity {par}", flush=True)
    en = {}
    for name, mask in (("last", np.eye(K, dtype=bool)[K - 1]), ("all", np.ones(K, bool)), ("first", np.eye(K, dtype=bool)[0])):
        for lam in (0.1, 1.0, 10.0):
            a_g, a_u, applied = guided_ddim_sample(model, cond, x_T, mask, lam, 1.0, E)
            r = float((E(a_g).mean() / E(a_u).mean()))
            disp = float((unnorm(a_g) - unnorm(a_u)).norm(dim=-1).mean())
            en[f"{name}:{lam}"] = dict(energy_ratio=r, disp=disp)
            print(f"[{task}] energy {name}:{lam} E/E0 {r:.3f} disp {disp:.4f}", flush=True)
    # kinematics over base rollouts
    pred, real, cos = [], [], []
    ids = list(range(n_env))
    for c in range(12):
        x_T = torch.randn((n_env, H, A), generator=torch.Generator().manual_seed(100 + c)).to(device)
        with torch.no_grad():
            a = steered_ddim_sample(model, {"state": obs}, x_T, 0, x_T)
        a_env = torch.clamp(unnorm(a), -1, 1).cpu().numpy()
        out_ = venv.step_chunk(ids, list(a.cpu().numpy()))
        for i, (o, p2, n, _) in enumerate(out_):
            for e_key, _, dims in spec["arms"]:
                dp = NOMINAL * a_env[i, :n][:, dims].sum(0)
                dr = p2[e_key] - pos[i][e_key]
                if np.linalg.norm(dp) > 1e-3:
                    pred.append(np.linalg.norm(dp))
                    real.append(np.linalg.norm(dr))
                    cos.append(float(dp @ dr / (np.linalg.norm(dp) * np.linalg.norm(dr) + 1e-9)))
        obs = torch.tensor(np.stack([o[0] for o in out_]), device=device)
        pos = [o[1] for o in out_]
    ratio = float(np.median(np.array(real) / np.array(pred)))
    print(f"[{task}] kinematics: realized / nominal {ratio:.3f} (median of {len(pred)}), mean cos {np.mean(cos):.3f}",
          flush=True)
    venv.close()
    # timing
    timing = {}
    for dev in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        m = load_policy(spec["policy"], K, dev)[0].eval()  # DDIM schedule tensors are not module buffers
        for b in (1, 64):
            ob = torch.as_tensor(np.repeat(obs[:1].cpu().numpy(), b, 0), device=dev)
            xt = torch.randn((b, H, A)).to(dev)
            p = [pos[0]] * b
            Eb = energy_for(spec, unnormalize_fn(nz["action_min"], nz["action_max"]), p, NOMINAL * ratio, dev)
            for name, mask in (("none", np.zeros(K, bool)), ("last", np.eye(K, dtype=bool)[K - 1]),
                               ("all", np.ones(K, bool))):
                guided_ddim_sample(m, {"state": ob}, xt, mask, 1.0, 1.0, Eb)
                ts = []
                for _ in range(5):
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    guided_ddim_sample(m, {"state": ob}, xt, mask, 1.0, 1.0, Eb)
                    if dev == "cuda":
                        torch.cuda.synchronize()
                    ts.append(time.time() - t0)
                timing[f"{dev}:b{b}:{name}"] = float(np.median(ts))
                print(f"[{task}] timing {dev} batch {b} {name}: {np.median(ts) * 1e3:.1f} ms", flush=True)
    json.dump(dict(task=task, parity=par, energy=en, pos_scale=NOMINAL * ratio, kin_ratio=ratio,
                   kin_cos=float(np.mean(cos)), timing=timing, torch_threads=torch.get_num_threads()),
              open(os.path.join(out, f"gate_{task}.json"), "w"), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=list(GUIDE_TASKS))
    p.add_argument("--n_env", type=int, default=8)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for t in a.tasks:
        gate(t, a.out, a.n_env, device)


if __name__ == "__main__":
    main()
