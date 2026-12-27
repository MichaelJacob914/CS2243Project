"""exp38: the steering window's noise level across VLAs, checkpoints and tasks (stdlib only, login-node safe).

One number per (model, checkpoint, task): t* = the noise level at which control authority O falls to .5, with
the authority measured by the uniform protocol (executed chunk, DSRL's own low-frequency noise):
  pi0.5 RoboCasa365   scripts/exp38/control_authority.py          -> authority_<task>/authority.csv
  pi0.5 / SmolVLA LIBERO, LIBERO-Plus
                      scripts/exp15/pi05_windows.py --w lowfreq --exec_dsrl 10 (exp38 P-C)
                                                              -> exp38_uniform/lowfreq/uniform_summary_exec_dsrl.json
Both samplers are uniform flow grids, so t = 1 - k / K. GR00T is measured by a different diagnostic
(scripts/exp35/diag/authority.py) and is reported in the text, not in this table.

Groups are (model, checkpoint). The last block compares the spread BETWEEN groups with the spread WITHIN a group
(tasks of one checkpoint), which is the question the table exists to answer.
"""
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from factor_summary import ROOT as ROBOCASA, crossing, load, times  # noqa: E402

PI05 = "/n/netscratch/qianqian_lab/Lab/mgjacob/pi05/exp38_uniform/lowfreq/uniform_summary_exec_dsrl.json"
SMOL = "/n/netscratch/qianqian_lab/Lab/mgjacob/smolvla/exp38_uniform/lowfreq/uniform_summary_exec_dsrl.json"
ROBOCASA_TASKS = ["PickPlaceToasterToCounter", "CoffeeSetupMug", "OpenStandMixerHead", "TurnOnElectricKettle",
                  "PickPlaceCounterToStove"]
K = 10


def robocasa():
    t = times(K, 1.0)
    out = []
    for task in ROBOCASA_TASKS:
        v = {s: ks for s, ks in load(os.path.join(ROBOCASA, f"authority_{task}", "authority.csv"), "vz").items()
             if len(ks) == K}
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        o = [mean([mean(v[s][k]) / mean(v[s][0]) for s in v]) for k in range(K)]
        out.append((task, len(v), crossing(t, o), None))
    return out


def libero(path):
    out = []
    for name, d in json.load(open(path))["settings"].items():
        lo, hi = d["mid_ci"]
        out.append((name, d["n_states"], 1 - d["mid"] / K, (1 - hi / K, 1 - lo / K)))
    return out


def main():
    groups = [("$\\pi_{0.5}$ RoboCasa365", robocasa()),
              ("$\\pi_{0.5}$ LIBERO / LIBERO-Plus", libero(PI05)),
              ("SmolVLA LIBERO-Plus", libero(SMOL))]
    means = []
    for label, rows in groups:
        print(f"\n{label}")
        for name, n, t, ci in rows:
            ci_s = f"  [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""
            print(f"  {name:28s} n={n:3d}  t* = {t:.3f}{ci_s}")
        ts = [r[2] for r in rows]
        means.append((label, statistics.mean(ts), min(ts), max(ts)))
        print(f"  {'group':28s}        mean {statistics.mean(ts):.3f}, range {min(ts):.3f}-{max(ts):.3f}, "
              f"spread {max(ts) - min(ts):.3f}")
    print("\nbetween groups: means " + ", ".join(f"{m:.3f}" for _, m, _, _ in means)
          + f"; range {max(m for _, m, _, _ in means) - min(m for _, m, _, _ in means):.3f}")
    print("within groups : largest task spread "
          f"{max(hi - lo for _, _, lo, hi in means):.3f}")


if __name__ == "__main__":
    main()
