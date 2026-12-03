"""Critical windows of a frozen diffusion policy, per state, with no RL training.

Reuses exp14's estimators unchanged (scripts/exp14/windows.py, measure.py). Per state:
  Stage 1   N1 = 256 samples from the deployed sampler (clamped DDIM from fresh x_T; exp14 used unclamped DDPM, which
            diverged on lift/can); PCA + GMM(1/2/3) + dip test -> is the state multimodal, plus a cluster labeler.
            The same on a Gaussian null fitted to those samples.
  Stage 2b  open fraction O_f(k) from B2 = 8 base trajectories x C2 = 32 noises:
            "plan" form  = re-noise the base action to step k and finish with deterministic DDIM;
            "steer" form = what steering does (keep x_T, inject w at step k; adsrl.sampler.steered_ddim_sample).
            O = within-base variance / variance over fresh samples: near 1 the feature is still open at k, near 0 it
            is decided. The Gaussian null in plan form is the reference ("what spread + schedule alone give").
Features: action (full chunk), grip<j> (sign of gripper dim j, chunk mean), cluster_label (multimodal states only).
States: random dataset states, normalized as the env does. Not run (unlike exp14): Stage 2a, the critic feature,
Stages 3-4 (simulator).

    python scripts/exp15/measure_windows.py --task can --ddim_steps 8 --n_states 100 --out <dir>/can_K8
Output per config dir: meta.json (task, K, noise levels, log-SNR per step), states.npy, state_XXX.pkl (resumable).
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
import torch

import paths  # noqa: F401  (sys.path: repo, exp14, DPPO)
import measure  # noqa: E402  exp14
import tasks as T  # noqa: E402
import windows as W  # noqa: E402  exp14

N1, B2, C2 = 256, 8, 32  # exp14 Stage 1 / Stage 2b sizes


def make_feat(task, labeler):
    def f(a):
        a = np.asarray(a, np.float32)
        out = {f"grip{j}": np.sign(a[:, :, j]).mean(1, keepdims=True).astype(np.float64) for j in T.GRIP[task]}
        out["action"] = a.reshape(len(a), -1).astype(np.float64)
        if labeler is not None:
            out["cluster_label"] = W.cluster_label_onehot(labeler, a)
        return out
    return f


@torch.no_grad()
def run_state(i, obs_np, model, task, dev):
    t0 = time.time()
    H, A = model.horizon_steps, model.action_dim
    gen = torch.Generator(device=dev).manual_seed(1_000_000 + i)
    o = torch.as_tensor(obs_np, device=dev)
    # Stage 1 samples from the deployed sampler (clamped DDIM from fresh x_T), not exp14's unclamped DDPM, which
    # diverged on lift/can in the smoke test (top eigenvalue 4312 in the [-1, 1] action box).
    samp = W.ddim_sample(model, {"state": o[None].expand(N1, -1)},
                         torch.randn((N1, H, A), device=dev, generator=gen)).cpu().numpy()
    ct = W.cluster_tests(samp, rng_seed=0)
    null = W.GaussNull(samp)
    gm = W.GaussEpsModel(model, null)
    nsamp = W.ddim_sample(gm, {"state": torch.zeros(N1, 1, device=dev)},
                          torch.randn((N1, H, A), device=dev, generator=gen)).cpu().numpy()
    ct_null = W.cluster_tests(nsamp, rng_seed=0)
    feat = make_feat(task, ct["labeler"] if ct["clustered"] else None)
    ks = list(range(len(W.ddim_levels(model))))
    xT = torch.randn((B2, H, A), device=dev, generator=gen)
    e2 = torch.randn((B2, C2, H, A), device=dev, generator=gen)
    w2 = torch.randn((B2, C2, H, A), device=dev, generator=gen)
    r2b, _, _ = measure.stage2b_policy(model, o, xT, e2, ks, feat, steer_w=w2)
    fresh = W.ddim_sample(model, {"state": o[None].expand(256, -1)},
                          torch.randn((256, H, A), device=dev, generator=gen)).cpu().numpy()
    tv = {n: W.total_var(v) for n, v in feat(fresh).items()}
    r_null = measure.stage2b_null(gm, torch.randn((B2, H, A), device=dev, generator=gen),
                                  torch.randn((B2, C2, H, A), device=dev, generator=gen), ks, feat)
    nfresh = W.ddim_sample(gm, {"state": torch.zeros(256, 1, device=dev)},
                           torch.randn((256, H, A), device=dev, generator=gen)).cpu().numpy()
    tvn = {n: W.total_var(v) for n, v in feat(nfresh).items()}
    O = {form: {n: W.open_fraction(v, tv[n]) for n, v in d.items()} for form, d in r2b.items()}
    O["null_plan"] = {n: W.open_fraction(v, tvn[n]) for n, v in r_null.items()}
    return {"i": i, "clustered": ct["clustered"], "n_comp": ct["n_comp"], "dbic": ct["dbic"], "dip_p": ct["dip_p"],
            "null_clustered": ct_null["clustered"], "lam": null.lam[::-1][:20].copy(), "O": O, "tv": tv,
            "seconds": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, help="a CKPT key, or dp:<task>_<cnn|transformer> (Diffusion Policy zoo)")
    ap.add_argument("--ddim_steps", type=int, required=True)
    ap.add_argument("--n_states", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(a.seed)
    model, info = T.load_policy(a.task, a.ddim_steps, dev)
    if info is not None:  # Diffusion Policy: observation windows from its own dataset class
        import dp_adapter

        states = dp_adapter.states(info, a.n_states, rng)
    else:
        states = T.dataset_states(a.task, a.n_states, rng)
    levels = W.ddim_levels(model)
    meta = {"task": a.task, "K": a.ddim_steps, "levels": levels.tolist(), "logsnr": W.logsnr(model, levels).tolist(),
            "ckpt": T.CKPT[a.task], "n_states": a.n_states, "seed": a.seed, "N1": N1, "B2": B2, "C2": C2}
    json.dump(meta, open(f"{a.out}/meta.json", "w"), indent=1)
    np.save(f"{a.out}/states.npy", states)
    for i, s in enumerate(states):
        p = f"{a.out}/state_{i:03d}.pkl"
        if os.path.exists(p):  # resumable (requeue)
            continue
        r = run_state(i, s, model, a.task, dev)
        pickle.dump(r, open(p + ".tmp", "wb"))
        os.replace(p + ".tmp", p)
        print(f"{a.task} K{a.ddim_steps} state {i} clustered={r['clustered']} (null {r['null_clustered']}) "
              f"lam1={r['lam'][0]:.4f} t={r['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
