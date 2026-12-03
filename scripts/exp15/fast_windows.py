"""Fast per-state critical-window estimators, scored against the full measurement from estimate.py.

Ground truth (per state, feature f in {action, grip<j>, cluster_label}): the step k where the decided fraction
1 - O_f(k) of the full design (8 base x_T x 32 steering noises per level, steer form) crosses 0.5.

Cheap estimators of the same quantity, with their cost in denoiser calls per state:
  drift-B     B plain DDIM runs from fresh x_T; record the clean estimate x0hat_j at every step; the window is
              where the remaining movement |x0hat_j - x0hat_final|^2 / |x0hat_0 - x0hat_final|^2 falls below 0.5.
              Cost B*K, i.e. free if done while sampling the action anyway (B = 1).
  branch-M    1 base x_T; at each level k, M steering noises (steer form); O(k) = within-branch variance /
              variance of the M fresh samples at k = 0; first k where 1 - O >= 0.5. Cost about M*K^2/2.
  bisect-M    branch-M evaluated only at the levels a binary search over k visits (about log2 K levels).
  const       leave-one-out median of the ground truth over the task's other states (= one fixed k per task).
  learned     ridge regression state -> ground-truth k, 5-fold cross-validated within the task (zero cost at run time).
Metrics per task x feature x estimator: mean |error| in steps, share within 1 step, Spearman over states.

    python scripts/exp15/fast_windows.py <dir>/can_K8 <dir>/one_leg_K20 ...   (dirs written by measure_windows.py)
Writes fastwin.json into each dir.
"""
import glob
import json
import pickle

import numpy as np
import torch

import paths  # noqa: F401  (sys.path: repo, exp14, DPPO)
import tasks as T  # noqa: E402
import windows as W  # noqa: E402  exp14
from adsrl.sampler import ddim_step, steered_ddim_sample  # noqa: E402


def mid(R, x):
    return float(W.curve_stats(x, np.asarray(R, float)[None])["mid"][0])


def feats(task, a):
    a = np.asarray(a, np.float64)
    out = {"action": a.reshape(len(a), -1)}
    for j in T.GRIP.get(task, []):
        out[f"grip{j}"] = np.sign(a[:, :, j]).mean(1, keepdims=True)
    return out


@torch.no_grad()
def drift(model, o, B, gen, K, H, A, dev):
    x = torch.randn((B, H, A), device=dev, generator=gen)
    cond = {"state": o[None].expand(B, -1)}
    x0s = []
    for j in range(K):
        x, x0, *_ = ddim_step(model, x, j, cond)
        x0s.append(x0)
    x0s = torch.stack(x0s)  # (K, B, H, A)
    d = ((x0s - x0s[-1:]) ** 2).flatten(2).sum(-1).mean(-1).cpu().numpy()  # (K,)
    return 1 - d / max(d[0], 1e-12)  # "decided" curve, 0 at k=0 .. 1 at the end


@torch.no_grad()
def branch_O(model, o, M, ks, gen, K, H, A, dev, task):
    """Open fraction at levels ks from one base x_T and M steering noises; total variance from k=0 branches."""
    xT = torch.randn((1, H, A), device=dev, generator=gen).expand(M, -1, -1)
    cond = {"state": o[None].expand(M, -1)}
    out = {}
    for k in sorted(set([0] + list(ks))):
        w = torch.randn((M, H, A), device=dev, generator=gen)
        a = steered_ddim_sample(model, cond, xT, torch.full((M,), k, dtype=torch.long, device=dev), w).cpu().numpy()
        out[k] = feats(task, a)
    O = {}
    for f in out[0]:
        tv = out[0][f].var(0, ddof=1).sum()
        O[f] = {k: (out[k][f].var(0, ddof=1).sum() / tv if tv > 1e-12 else np.nan) for k in ks}
    return O


def bisect(model, o, M, gen, K, H, A, dev, task, feat):
    lo, hi, seen = 0, K - 1, {}
    while hi - lo > 1:
        m = (lo + hi) // 2
        seen.update({k: v for k, v in branch_O(model, o, M, [m], gen, K, H, A, dev, task)[feat].items()})
        if 1 - seen[m] >= 0.5:
            hi = m
        else:
            lo = m
    return hi - 0.5, len(seen)


def ridge_cv(X, y, lam=1.0, folds=5, seed=0):
    ok = ~np.isnan(y)
    X, y = X[ok], y[ok]
    pred = np.full(len(y), np.nan)
    if len(y) < 2 * folds:
        return np.full(len(ok), np.nan)
    idx = np.random.default_rng(seed).permutation(len(y))
    for f in range(folds):
        te = idx[f::folds]
        tr = np.setdiff1d(idx, te)
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xt = np.c_[(X[tr] - mu) / sd, np.ones(len(tr))]
        wgt = np.linalg.solve(Xt.T @ Xt + lam * np.eye(Xt.shape[1]), Xt.T @ y[tr])
        pred[te] = np.c_[(X[te] - mu) / sd, np.ones(len(te))] @ wgt
    out = np.full(len(ok), np.nan)
    out[ok] = pred
    return out


def score(gt, est):
    ok = ~np.isnan(gt) & ~np.isnan(est)
    if ok.sum() < 5:
        return None
    from scipy.stats import spearmanr
    e = np.abs(gt[ok] - est[ok])
    rho = spearmanr(gt[ok], est[ok]).correlation if np.std(est[ok]) > 0 else np.nan
    return {"n": int(ok.sum()), "mae": float(e.mean()), "within1": float((e <= 1).mean()), "spearman": float(rho)}


def main(dirs, n_max=100, Ms=(4, 8, 16)):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for d in dirs:
        meta = json.load(open(f"{d}/meta.json"))
        task, K = meta["task"], meta["K"]
        pk = sorted(glob.glob(f"{d}/state_*.pkl"))[:n_max]
        rs = [pickle.load(open(p, "rb")) for p in pk]
        states = np.load(f"{d}/states.npy")[: len(rs)]
        model, _ = T.load_policy(task, K, dev)
        H, A = model.horizon_steps, model.action_dim
        xk = np.arange(K, dtype=float)
        fnames = sorted({f for r in rs for f in r["O"]["steer"] if f != "cluster_label"}) + ["cluster_label"]
        gt = {f: np.array([mid(1 - r["O"]["steer"][f], xk) if f in r["O"]["steer"] else np.nan for r in rs]) for f in fnames}
        est = {}
        for i, (r, s) in enumerate(zip(rs, states)):
            gen = torch.Generator(device=dev).manual_seed(7_000_000 + i)
            o = torch.as_tensor(s, device=dev)
            for B in (1, 4):
                est.setdefault(f"drift-{B}", []).append(mid(drift(model, o, B, gen, K, H, A, dev), xk))
            for M in Ms:
                O = branch_O(model, o, M, list(range(K)), gen, K, H, A, dev, task)
                for f in fnames:
                    if f in O:
                        est.setdefault(f"branch-{M}:{f}", []).append(mid(1 - np.array([O[f][k] for k in range(K)]), xk))
                b, nl = bisect(model, o, M, gen, K, H, A, dev, task, "action")
                est.setdefault(f"bisect-{M}:action", []).append(b)
        res = {"task": task, "K": K, "n": len(rs), "gt_median": {f: float(np.nanmedian(g)) if np.isfinite(g).any() else None for f, g in gt.items()},
               "gt_iqr": {f: [float(np.nanpercentile(g, 25)), float(np.nanpercentile(g, 75))] if np.isfinite(g).any() else None for f, g in gt.items()},
               "scores": {}}
        for f, g in gt.items():
            sc = {}
            loo = np.array([np.nanmedian(np.delete(g, i)) if np.isfinite(np.delete(g, i)).any() else np.nan for i in range(len(g))])
            sc["const"] = score(g, loo)
            sc["learned"] = score(g, ridge_cv(states.astype(np.float64), g))
            for name, v in est.items():
                if name.startswith("drift") or name.endswith(":" + f):
                    sc[name] = score(g, np.array(v, float))
            res["scores"][f] = sc
        json.dump(res, open(f"{d}/fastwin.json", "w"), indent=1)
        print(f"\n== {task} K={K} n={len(rs)}  ground-truth median step / IQR: "
              + ", ".join(f"{f} {res['gt_median'][f]} {res['gt_iqr'][f]}" for f in gt if res["gt_median"][f] is not None), flush=True)
        for f, sc in res["scores"].items():
            for name, s in sc.items():
                if s:
                    print(f"  {f:13s} {name:22s} n={s['n']:3d} MAE {s['mae']:.2f}  within1 {s['within1']:.2f}  rho {s['spearman']:.2f}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--n_max", type=int, default=100, help="states per dir (the study used 60)")
    a = ap.parse_args()
    main(a.dirs, n_max=a.n_max)
