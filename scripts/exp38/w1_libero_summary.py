"""exp38 W1-LIBERO: does pi0.5 LIBERO's authority window sit at a noise level or a chain fraction? (numpy; CPU job)

Inputs: P-C's uniform-grid state files (<pi05>/exp38_uniform/lowfreq/<setting>/state_*.pkl) and the shifted-grid
rerun (<pi05>/exp38_uniform/lowfreq_shift3/...), both V(k) / V(0) on DSRL's executed 10 steps.
Per setting, at shifted-grid steps j = 8 (t = .4286) and j = 9 (t = .25):
  H_noise    predicts O_3(j) = O_1 interpolated at the same noise level t_j (uniform index 10 (1 - t_j));
  H_fraction predicts O_3(j) = O_1(j), the same chain position.
Measured O_3(j) with a bootstrap 95 % interval over states; predictions carry their own bootstrap interval over the
uniform-grid states (independent resampling: rollouts are not bit-reproducible, so states are not paired).
Also t* (O = .5 crossing in t) on each grid where it crosses before the last steering step.
Decision rule (written 2026-12-26 23:50 before launch, exp_38): see the log.
"""
import glob
import json
import os
import pickle

import numpy as np

ROOT = "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/exp38_uniform"
SETTINGS = ["libero_90_14", "libero_90_28", "libero_90_77", "libero_10_8", "plus:obj_r324_0", "plus:goal_c296_0"]
K, SHIFT, FEATURE, NBOOT = 10, 3.0, "exec_dsrl", 2000


def shifted_times(shift):
    u = 1 - np.arange(K + 1) / K
    return shift * u / (1 + (shift - 1) * u)


def curves(d):
    rows = []
    for path in sorted(glob.glob(os.path.join(d, "state_*.pkl"))):
        v = np.asarray(pickle.load(open(path, "rb"))["V"][FEATURE], float)
        rows.append(v / v[0])
    return np.stack(rows)


def at_uniform_index(O, kf):
    """O (..., K) at fractional uniform index kf (linear)."""
    i = int(np.floor(kf))
    f = kf - i
    return O[..., i] if f == 0 else O[..., i] * (1 - f) + O[..., i + 1] * f


def t_star(t, o):
    for k in range(1, len(o)):
        if o[k] <= 0.5 < o[k - 1]:
            return t[k - 1] + (o[k - 1] - 0.5) / (o[k - 1] - o[k]) * (t[k] - t[k - 1])
    return float("nan")


def boot_means(r, rng):
    return np.stack([r[rng.integers(0, len(r), len(r))].mean(0) for _ in range(NBOOT)])


def main():
    rng = np.random.default_rng(0)
    t1, t3 = 1 - np.arange(K) / K, shifted_times(SHIFT)[:K]
    out, votes = {}, {"H_noise": 0, "H_fraction": 0, "neither": 0}
    for s in SETTINGS:
        r1, r3 = curves(os.path.join(ROOT, "lowfreq", s)), curves(os.path.join(ROOT, "lowfreq_shift3", s))
        b1, b3 = boot_means(r1, rng), boot_means(r3, rng)
        rec = {"n1": len(r1), "n3": len(r3), "O1": r1.mean(0).round(3).tolist(), "O3": r3.mean(0).round(3).tolist(),
               "t1_star": round(float(t_star(t1, r1.mean(0))), 3), "t3_star": round(float(t_star(t3, r3.mean(0))), 3)}
        ok = []
        for j in (8, 9):
            kf = (1 - t3[j]) * K
            meas, meas_b = r3.mean(0)[j], b3[:, j]
            hn, hn_b = at_uniform_index(r1.mean(0), kf), at_uniform_index(b1, kf)
            hf, hf_b = r1.mean(0)[j], b1[:, j]
            ci = np.percentile(meas_b, [2.5, 97.5])
            near_noise = abs(meas - hn) < abs(meas - hf)
            excl = not (ci[0] <= hf <= ci[1]) if near_noise else not (ci[0] <= hn <= ci[1])
            rec[f"j{j}"] = {"t": round(float(t3[j]), 4), "measured": round(float(meas), 3),
                            "ci": [round(float(x), 3) for x in ci],
                            "H_noise": round(float(hn), 3), "H_noise_ci": np.percentile(hn_b, [2.5, 97.5]).round(3).tolist(),
                            "H_fraction": round(float(hf), 3), "H_fraction_ci": np.percentile(hf_b, [2.5, 97.5]).round(3).tolist(),
                            "nearer": "H_noise" if near_noise else "H_fraction", "excludes_other": bool(excl)}
            ok.append(("H_noise" if near_noise else "H_fraction") if excl else "neither")
        rec["verdict"] = ok[0] if ok[0] == ok[1] else "neither"
        votes[rec["verdict"]] += 1
        out[s] = rec
        print(f"{s:18s} n {len(r1)}/{len(r3)}  t* {rec['t1_star']:.3f} -> {rec['t3_star']:.3f}  "
              + "  ".join(f"j{j}: meas {rec[f'j{j}']['measured']:.2f} {rec[f'j{j}']['ci']} "
                          f"Hn {rec[f'j{j}']['H_noise']:.2f} Hf {rec[f'j{j}']['H_fraction']:.2f}" for j in (8, 9))
              + f"  -> {rec['verdict']}", flush=True)
    overall = ("H_noise" if votes["H_noise"] >= 5 else "H_fraction" if votes["H_fraction"] >= 5 else "mixed")
    print(f"votes {votes}  overall: {overall}")
    json.dump({"settings": out, "votes": votes, "overall": overall},
              open(os.path.join(ROOT, "w1_libero_summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
