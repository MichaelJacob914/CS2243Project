"""Stage 0 gate: does the rebuilt environment reproduce the can numbers of exp_1 (2026-11-03)?

Reference = mean stochastic eval success over the evals at 72k-192k env steps, averaged over seeds:
fixed k=0 0.533 (seeds 0.552, 0.505, 0.542), fixed k=4 0.551 (0.585, 0.518). Evals are unpaired and
noisy (200 episodes, SE ~0.035 each), so the gate is |ours - reference| <= TOL on the seed mean.

    python scripts/chain/gate_regression.py results/chain/s0_regression
"""
import csv
import glob
import json
import os
import sys

REF = {"k0": 0.533, "k4": 0.551}
TOL = 0.10


def window_mean(path, mode):
    v = [float(r["success"]) for r in csv.DictReader(open(path)) if r["mode"] == mode and 72000 <= int(r["env_steps"]) <= 192500]
    return sum(v) / len(v), len(v)


def main(d):
    out, ok = {}, True
    for arm, ref in REF.items():
        runs = sorted(glob.glob(os.path.join(d, f"{arm}_s*.csv")))
        stoch = [window_mean(p, "stoch") for p in runs]
        det = [window_mean(p, "det")[0] for p in runs]
        m = sum(s for s, _ in stoch) / len(stoch)
        passed = abs(m - ref) <= TOL
        ok &= passed
        out[arm] = {"stoch_mean": round(m, 4), "stoch_per_seed": [round(s, 4) for s, _ in stoch], "n_evals": [n for _, n in stoch],
                    "det_mean": round(sum(det) / len(det), 4), "reference_stoch": ref, "tol": TOL, "pass": passed}
        print(f"{arm}: ours {m:.3f} {out[arm]['stoch_per_seed']} vs reference {ref:.3f} (tol {TOL}) -> {'PASS' if passed else 'FAIL'}; det {out[arm]['det_mean']:.3f}")
    json.dump(out, open(os.path.join(d, "gate.json"), "w"), indent=1)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
