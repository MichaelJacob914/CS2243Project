"""Summarize pi05_windows.py outputs per task.

For each task dir (<suite>_<task>): window midpoints (step k and log-SNR), mean open-fraction curves, and the rule's
step k* = floor(median midpoint) - 1. Where --authority_only samples exist (auth_XXXX.pkl), also the action spread
(top covariance eigenvalue lambda_1) and the exact Gaussian-null window: the window that a Gaussian with the policy's
own covariance would show under the same steering sampler, i.e. what spread + the flow schedule alone produce.

    python scripts/exp15/pi05_summarize.py <dir>     (prints a report, writes <dir>/summary.json)
"""
import glob
import json
import os
import pickle
import sys

import numpy as np

import paths  # noqa: F401  (sys.path: exp14)
import windows as W  # noqa: E402  exp14

FEATURES = ("action", "exec", "grip")


def null_open_fraction(lam, K=10):
    """Exact Gaussian-null open fraction O(k), k = 0..K-1, for the steered Euler sampler (adsrl_pi0/sampler.py:
    t_j = 1 - j/K; steering at k re-noises the clean estimate, x_k = t_k w + (1 - t_k) a_hat_{k-1}).

    Data N(mu, diag(lam)) in its eigenbasis: the flow velocity E[eps - a | x_t] is linear in x_t, so the output is
    c_T * x_T + c_w * w per eigendirection, and O(k) = sum_i c_w,i(k)^2 / sum_i c_w,i(0)^2 (within-base variance
    over total variance). The mean mu does not affect variances."""
    lam = np.clip(np.asarray(lam, float), 1e-10, None)
    c_w_by_k = []
    for k in range(K):
        c_T, c_w = (np.zeros_like(lam), np.ones_like(lam)) if k == 0 else (np.ones_like(lam), np.zeros_like(lam))
        for j in range(K):
            t, t_next = 1 - j / K, 1 - (j + 1) / K
            g = (t - (1 - t) * lam) / ((1 - t) ** 2 * lam + t ** 2)  # velocity = g * x
            a_hat = 1 - t * g  # clean estimate = a_hat * x
            if k == j + 1:  # re-noise with w at the next level
                c_T, c_w = (1 - t_next) * a_hat * c_T, t_next + (1 - t_next) * a_hat * c_w
            else:  # Euler step x <- x - v / K
                c_T, c_w = (1 - g / K) * c_T, (1 - g / K) * c_w
        c_w_by_k.append(c_w)
    c = np.array(c_w_by_k)
    return (c ** 2).sum(1) / (c[0] ** 2).sum()


def spectra(samples):
    """samples (N, H, 7) -> descending covariance eigenvalues of each feature (action / exec / grip)."""
    n = len(samples)
    f = {"action": samples.reshape(n, -1), "exec": samples[:, :5].reshape(n, -1), "grip": samples[:, :5, 6].reshape(n, -1)}
    return {k: np.sort(np.linalg.eigvalsh(np.atleast_2d(np.cov(v.T.astype(np.float64)))))[::-1] for k, v in f.items()}


def midpoints(curves, xk):
    """Per-state window midpoints: where the decided fraction 1 - O crosses 0.5 (exp14 curve_stats)."""
    return np.array([W.curve_stats(xk, 1 - c)["mid"] for c in curves], float)


def summarize_task(d):
    meta = json.load(open(f"{d}/meta.json"))
    K = meta["K"]
    xk = np.arange(K, dtype=float)
    Os = [pickle.load(open(p, "rb"))["O"] for p in sorted(glob.glob(f"{d}/state_*.pkl"))]
    res = {"prompt": meta["prompt"], "base_success": meta["base_success"], "n_states": len(Os)}
    for f in FEATURES:
        C = np.stack([o[f] for o in Os])  # (states, K)
        mids = midpoints(C, xk)
        t = 1 - mids / K
        res[f] = {"mid_median": float(np.nanmedian(mids)), "mid_q25": float(np.nanpercentile(mids, 25)),
                  "mid_q75": float(np.nanpercentile(mids, 75)), "frac_undefined": float(np.isnan(mids).mean()),
                  "logsnr_median": float(np.nanmedian(2 * np.log((1 - t) / t))),
                  "O_mean": np.nanmean(C, 0).round(3).tolist(), "rule_k": int(np.floor(np.nanmedian(mids))) - 1 if np.isfinite(mids).any() else None}  # None: never opens (e.g. a gripper that never moves)

    auths = sorted(glob.glob(f"{d}/auth_*.pkl"))
    if auths:
        A = [pickle.load(open(p, "rb")) for p in auths]
        sp = [spectra(a["samples"]) for a in A]
        pairs = [(a, p.replace("auth_", "state_")) for a, p in zip(A, auths)]
        # the authority run re-collects states with the same seeds; LIBERO rollouts are not always bit-reproducible
        res["frac_same_states"] = float(np.mean([a["chunk_index"] == pickle.load(open(q, "rb"))["chunk_index"]
                                                 for a, q in pairs if os.path.exists(q)]))
        res["lam1_median"] = float(np.median([x["action"][0] for x in sp]))
        res["total_var_median"] = float(np.median([x["action"].sum() for x in sp]))
        for f in FEATURES:
            Cn = np.stack([null_open_fraction(x[f], K) for x in sp])
            mn = midpoints(Cn, xk)
            res[f]["null_mid_median"] = float(np.nanmedian(mn)) if np.isfinite(mn).any() else None
            res[f]["null_frac_undefined"] = float(np.isnan(mn).mean())
            res[f]["O_null_mean"] = Cn.mean(0).round(3).tolist()
    return res


def report(name, r):
    print(f"{name:13s} base {r['base_success']:.2f}  n {r['n_states']}  '{r['prompt']}'")
    for f in FEATURES:
        x = r[f]
        null = f"  null mid {x['null_mid_median']:.2f}" if x.get("null_mid_median") is not None else ""
        print(f"  {f:6s} mid {x['mid_median']:.2f} [{x['mid_q25']:.1f}, {x['mid_q75']:.1f}]  log-SNR "
              f"{x['logsnr_median']:+.2f}  undefined {x['frac_undefined']:.2f}  rule k {x['rule_k']}{null}")
    print(f"  O_action      {r['action']['O_mean']}")
    if "lam1_median" in r:
        print(f"  O_null_action {r['action']['O_null_mean']}")
        print(f"  spread: lambda_1 {r['lam1_median']:.4f}, total var {r['total_var_median']:.3f}, "
              f"same states {r['frac_same_states']:.2f}")


def main(root):
    out = {}
    for d in sorted(glob.glob(f"{root}/*_*")):
        if os.path.exists(f"{d}/meta.json"):
            out[os.path.basename(d)] = summarize_task(d)
            report(os.path.basename(d), out[os.path.basename(d)])
    json.dump(out, open(f"{root}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
