"""exp38 N1: does a Gaussian with the policy's own action covariance predict pi0.5 RoboCasa's steering window?

Per state (control_authority.py --k0_samples: N fresh unsteered chunks, normalized model space): the covariance
eigenvalues of the executed chunk (first 5 steps x 12 real dims) and of the whole chunk, then the exact Gaussian-null
open fraction O_null(k) of exp15 (scripts/exp15/pi05_summarize.py null_open_fraction, copied: that module imports
exp14's torch code). Compared with the measured full-noise authority O(k) = vz(k) / vz(0) of the same task
(authority_full_<task>, executed chunk; the same within-base / total variance definition). Midpoint = the k where O
crosses 0.5 (linear interpolation), per state, then the median over states.

    python scripts/exp38/null_summary.py PickPlaceToasterToCounter [...]
"""
import csv
import glob
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = "/n/netscratch/qianqian_lab/Lab/mgjacob/exp33_robocasa/exp38"
K, EXEC = 10, 5


def null_open_fraction(lam, K=10):
    """scripts/exp15/pi05_summarize.py null_open_fraction, unchanged."""
    lam = np.clip(np.asarray(lam, float), 1e-10, None)
    c_w_by_k = []
    for k in range(K):
        c_T, c_w = (np.zeros_like(lam), np.ones_like(lam)) if k == 0 else (np.ones_like(lam), np.zeros_like(lam))
        for j in range(K):
            t, t_next = 1 - j / K, 1 - (j + 1) / K
            g = (t - (1 - t) * lam) / ((1 - t) ** 2 * lam + t ** 2)
            a_hat = 1 - t * g
            if k == j + 1:
                c_T, c_w = (1 - t_next) * a_hat * c_T, t_next + (1 - t_next) * a_hat * c_w
            else:
                c_T, c_w = (1 - g / K) * c_T, (1 - g / K) * c_w
        c_w_by_k.append(c_w)
    c = np.array(c_w_by_k)
    return (c ** 2).sum(1) / (c[0] ** 2).sum()


def midpoint(o):
    """First k where O crosses 0.5, linearly interpolated (nan if it never does)."""
    for k in range(1, len(o)):
        if o[k - 1] >= .5 > o[k]:
            return k - 1 + (o[k - 1] - .5) / (o[k - 1] - o[k])
    return float("nan")


def measured(task):
    v = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(os.path.join(ROOT, f"authority_full_{task}", "authority.csv"))):
        v[(int(r["seed"]), int(r["chunk"]))][int(r["k"])].append(float(r["vz"]))
    return {s: np.array([np.mean(ks[k]) for k in range(K)]) / np.mean(ks[0]) for s, ks in v.items() if len(ks) == K}


def main(tasks):
    for task in tasks:
        files = sorted(glob.glob(os.path.join(ROOT, f"k0null_{task}", "k0_*.npy")))
        meas = measured(task)
        rows = []
        for f in files:
            seed, chunk = map(int, os.path.basename(f)[3:-4].split("_"))
            x = np.load(f).astype(np.float64)  # (N, H, 12)
            n = len(x)
            spec = {name: np.sort(np.linalg.eigvalsh(np.cov(v.reshape(n, -1).T)))[::-1]
                    for name, v in (("exec", x[:, :EXEC]), ("whole", x))}
            o_null = null_open_fraction(spec["exec"], K)
            lam = spec["exec"]
            rows.append(dict(state=(seed, chunk), null=o_null, null_mid=midpoint(o_null),
                             meas=meas.get((seed, chunk)), top1=lam[0] / lam.sum(), top3=lam[:3].sum() / lam.sum(),
                             sd1=np.sqrt(lam[0]), total=lam.sum()))
        both = [r for r in rows if r["meas"] is not None]
        if not rows:
            print(f"{task}: no k0 samples yet")
            continue
        med = lambda xs: float(np.nanmedian(xs))  # noqa: E731
        mm = [midpoint(r["meas"]) for r in both]
        print(f"{task}: {len(rows)} states ({len(both)} with measured authority)")
        print(f"  exec spectrum: top-1 share {med([r['top1'] for r in rows]):.2f}, top-3 {med([r['top3'] for r in rows]):.2f}, "
              f"sqrt(lambda_1) {med([r['sd1'] for r in rows]):.3f}, total var {med([r['total'] for r in rows]):.3f}")
        print(f"  midpoint (step k): null median {med([r['null_mid'] for r in rows]):.2f}, measured median {med(mm):.2f}, "
              f"median |null - measured| per state {med([abs(r['null_mid'] - m) for r, m in zip(both, mm)]):.2f}")
        print("  O_null mean  " + " ".join(f"{x:.2f}" for x in np.mean([r["null"] for r in rows], 0)))
        if both:
            print("  O_meas mean  " + " ".join(f"{x:.2f}" for x in np.mean([r["meas"] for r in both], 0)))


if __name__ == "__main__":
    main(sys.argv[1:])
