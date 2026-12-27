"""exp38 M1 (Q7): is pi0.5's action MODE decided earlier than its action VARIANCE resolves?

Input: control_authority.py --w full --save_raw states, raw_<seed>_<chunk>.npy of shape (K, M * R, EXEC, n_real): for
each flow step k, M base noises x R fresh re-noise draws at k (row = m * R + r), the executed chunk in normalized space.

Per state:
  modes      the 64 k = 0 samples (all fresh) projected on their top principal component; bimodal if Sarle's bimodality
             coefficient BC > 5/9 (modality_check.py); 2 modes by splitting the projection at the largest gap of its
             1-D 2-means (k-means on the line, initialized at the quartiles).
  C(k)       mean over the M bases of the fraction of the R branches in the base's majority mode (each k's samples
             assigned to the nearer k = 0 centroid on the same PC); normalized c(k) = (C(k) - C(0)) / (1 - C(0)).
  O(k)       within-base variance of the executed chunk / its k = 0 value (the authority, full noise).
  mode midpoint      first k where c crosses .5 upward (interpolated); variance midpoint: first k where O crosses .5
                     downward; Gaussian null midpoint from the k = 0 sample covariance (null_summary.null_open_fraction).
Prints per task, over bimodal and unimodal states: mean midpoints, the mean gap (variance - mode), and the Spearman
correlation of that gap with the null gap (null - variance midpoint) over bimodal states.
    python scripts/exp38/mode_commitment.py <task> [...]
"""
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modality_check import bimodality  # noqa: E402
from null_summary import ROOT, midpoint, null_open_fraction  # noqa: E402

R_DRAWS = 8


def crossing_up(c):
    for k in range(1, len(c)):
        if c[k - 1] < .5 <= c[k]:
            return k - 1 + (.5 - c[k - 1]) / (c[k] - c[k - 1])
    return float("nan")


def two_means_1d(p, iters=50):
    c = np.quantile(p, [.25, .75])
    for _ in range(iters):
        lab = np.abs(p[:, None] - c[None]).argmin(1)
        new = np.array([p[lab == j].mean() if (lab == j).any() else c[j] for j in (0, 1)])
        if np.allclose(new, c):
            break
        c = new
    return c


def rank(v):
    return np.argsort(np.argsort(v))


def state_stats(raw):
    K, N = raw.shape[:2]
    M, R = N // R_DRAWS, R_DRAWS
    f = raw.reshape(K, N, -1).astype(np.float64)
    x0 = f[0] - f[0].mean(0)
    lam, vec = np.linalg.eigh(np.cov(x0.T))
    pc = vec[:, -1]
    bc = bimodality(x0 @ pc)
    cent = two_means_1d(x0 @ pc)
    within = ((f.reshape(K, M, R, -1) - f.reshape(K, M, R, -1).mean(2, keepdims=True)) ** 2).sum(-1).sum(-1).mean(-1) / (R - 1)
    O = within / within[0]
    C = []
    for k in range(K):
        lab = np.abs(((f[k] - f[0].mean(0)) @ pc)[:, None] - cent[None]).argmin(1).reshape(M, R)
        C.append(np.mean([max(l.mean(), 1 - l.mean()) for l in lab]))
    C = np.array(C)
    c = (C - C[0]) / max(1 - C[0], 1e-9)
    return dict(bc=bc, mode_mid=crossing_up(c), var_mid=midpoint(O), null_mid=midpoint(null_open_fraction(lam[::-1], K)),
                c=c, O=O)


def main(tasks):
    for task in tasks:
        files = sorted(glob.glob(os.path.join(ROOT, f"authority_raw_full_{task}", "raw_*.npy")))
        S = [state_stats(np.load(p)) for p in files]
        if not S:
            print(f"{task}: no raw states")
            continue
        for name, sel in (("bimodal", [s for s in S if s["bc"] > 5 / 9]), ("unimodal", [s for s in S if s["bc"] <= 5 / 9])):
            if not sel:
                continue
            mm = np.array([s["mode_mid"] for s in sel])
            vm = np.array([s["var_mid"] for s in sel])
            nm = np.array([s["null_mid"] for s in sel])
            ok = np.isfinite(mm) & np.isfinite(vm)
            gap = vm[ok] - mm[ok]
            ok2 = ok & np.isfinite(nm)
            rho = (np.corrcoef(rank(vm[ok2] - mm[ok2]), rank(nm[ok2] - vm[ok2]))[0, 1]
                   if ok2.sum() > 3 else float("nan"))
            cbar = np.nanmean([s["c"] for s in sel], 0)
            obar = np.nanmean([s["O"] for s in sel], 0)
            print(f"{task:<26} {name:<8} n {len(sel):>2} (finite {ok.sum():>2})  mode mid {np.nanmean(mm):.2f}  "
                  f"var mid {np.nanmean(vm):.2f}  null mid {np.nanmean(nm):.2f}  gap var-mode {gap.mean():+.2f} "
                  f"(median {np.median(gap):+.2f})  spearman(gap, null-var) {rho:+.2f}")
            print(f"{'':<36}c(k) " + " ".join(f"{v:.2f}" for v in cbar) + "   O(k) " + " ".join(f"{v:.2f}" for v in obar))


if __name__ == "__main__":
    main(sys.argv[1:])
