"""A11 mechanism: does the REWARD's conditional variance resolve earlier, as a chain fraction, at higher resolution?

rho_cond(k) = 1 - E_items[Var(E | x_k)] / E_items[Var(E | x_0)] from the 8 candidate energies stored in each bon-8
row, the same quantity summarize.py writes to resolved_variance.txt (stdlib only here, so it runs on the login
node). tau_var = first k with rho_cond >= 0.5, reported as a chain fraction.

If the best-of-N half-gain point moves earlier with the state dimension (A11(a)) because the reward-relevant
variance resolves earlier, tau_var must move with it. If tau_var does not move, the explanation is wrong.
"""
import csv
import os
import sys
from collections import defaultdict

from bench_tables import E32

K = 20
CELLS = {
    512: f"{E32}/runs/sd35_t2i",
    768: f"{E32}/a11/a11_sd35_pickscore_res768",
    1024: f"{E32}/a11/a11_sd35_pickscore_res1024",
}
TASK = "pickscore"


def var(v):
    m = sum(v) / len(v)
    return sum((x - m) ** 2 for x in v) / (len(v) - 1)


def rho_cond(d, task):
    per = defaultdict(list)  # k -> one list of 8 candidate energies per item
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("results_shard") and fn.endswith(".csv")):
            continue
        for r in csv.DictReader(open(os.path.join(d, fn))):
            if r["task"] == task and r["method"] == "bon" and r.get("cand_energies") and r["cond"].endswith("_n8"):
                per[int(r["k"])].append([float(x) for x in r["cand_energies"].split(";")])
    if 0 not in per:
        return None, None, 0
    within = {k: sum(var(c) for c in per[k]) / len(per[k]) for k in sorted(per)}
    rho = {k: 1 - within[k] / within[0] for k in within}
    tau = next((k for k in sorted(rho) if rho[k] >= 0.5), None)
    return rho, tau, len(per[0])


def main():
    print(f"SD3.5-M / {TASK}, K = {K}: when does the reward's conditional variance resolve?")
    for res in sorted(CELLS):
        d = CELLS[res]
        if not os.path.isdir(d):
            print(f"{res:>5} px  (missing {d})")
            continue
        rho, tau, n = rho_cond(d, TASK)
        if rho is None:
            print(f"{res:>5} px  (no bon rows yet)")
            continue
        tau_txt = f"k{tau} f={tau / K:.2f}" if tau is not None else "never"
        print(f"\n{res:>5} px  n={n:>3}  dims={16 * (res // 8) ** 2:,}  tau_var(cond) = {tau_txt}")
        print("       rho_cond by fraction: " +
              "  ".join(f"{k / K:.2f}:{v:.3f}" for k, v in sorted(rho.items())))


if __name__ == "__main__":
    sys.exit(main())
