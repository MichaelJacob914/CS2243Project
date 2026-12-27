"""exp32 summary: paired gains over the unsteered sample of the same item, per (model, task, method, cond).

    python scripts/exp32/summarize.py RUN_DIR [RUN_DIR ...] --out figures/exp32
Reads every results_shard*.csv under the run dirs. For each metric, gain = value - base value of the same (task,
item); reports mean and 95 % CI (normal approx., n items) and writes OUT/summary.csv, OUT/summary.txt and one figure
per (model, task): rows = metrics, x = step k, lines = methods (guide1 at each strength, bon, nopt, renoise, mix).
Also writes OUT/resolved_variance.txt: rho_f(k) from the candidate energies stored in the bon rows.
"""
import argparse
import csv
import glob
import math
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

METRICS = ["energy", "r_aesthetic", "r_clip", "r_pickscore", "r_hps", "r_imagereward", "cn_cls", "psnr", "lpips",
           "delta_lat"]
LABEL = {"energy": "proxy energy (lower = better)", "r_aesthetic": "aesthetic", "r_clip": "CLIPScore",
         "r_pickscore": "PickScore", "r_hps": "HPSv2.1", "r_imagereward": "ImageReward", "cn_cls": "ConvNeXt p(class)",
         "psnr": "PSNR (dB)", "lpips": "LPIPS (lower = better)", "delta_lat": "latent change / sqrt(D)"}


def load(dirs):
    rows = []
    for d in dirs:
        for p in glob.glob(os.path.join(d, "**", "results_shard*.csv"), recursive=True):
            rows += list(csv.DictReader(open(p)))
    return rows


def mean_ci(v):
    n = len(v)
    m = sum(v) / n
    if n < 2:
        return m, float("nan"), n
    sd = math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1))
    return m, 1.96 * sd / math.sqrt(n), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = load(args.dirs)
    base = {}
    for r in rows:
        if r["method"] == "base":
            base[(r["model"], r["task"], r["item"])] = r
    gains = defaultdict(lambda: defaultdict(list))  # (model, task, method, cond, k, lam) -> metric -> [gain]
    for r in rows:
        b = base.get((r["model"], r["task"], r["item"]))
        if b is None or r["method"] == "base":
            continue
        key = (r["model"], r["task"], r["method"], r["cond"], int(r["k"]), r["lam_rel"])
        for mname in METRICS:
            if r.get(mname, "") not in ("", None) and b.get(mname, "") not in ("", None):
                gains[key][mname].append(float(r[mname]) - float(b[mname]))
    present = [mn for mn in METRICS if any(mn in g for g in gains.values())]
    with open(os.path.join(args.out, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "task", "method", "cond", "k", "lam_rel", "n"] + sum([[m, m + "_ci"] for m in present], []))
        for key in sorted(gains):
            g = gains[key]
            n = max(len(v) for v in g.values())
            vals = []
            for mn in present:
                m, ci, _ = mean_ci(g[mn]) if g.get(mn) else (float("nan"), float("nan"), 0)
                vals += [round(m, 5), round(ci, 5)]
            w.writerow(list(key) + [n] + vals)
    # text table: per (model, task), method rows x k, gain of the proxy energy and of the held-out metrics
    lines = []
    for mt in sorted({(k[0], k[1]) for k in gains}):
        lines.append(f"\n## {mt[0]} / {mt[1]}  (gain over the unsteered sample of the same item, mean over items)")
        for key in sorted(k for k in gains if (k[0], k[1]) == mt):
            g = gains[key]
            s = "  ".join(f"{mn}={mean_ci(g[mn])[0]:+.3f}" for mn in present if g.get(mn))
            lines.append(f"{key[2]:9s} {key[3]:16s} n={len(next(iter(g.values()))):3d}  {s}")
    open(os.path.join(args.out, "summary.txt"), "w").write("\n".join(lines))
    # figures
    for mt in sorted({(k[0], k[1]) for k in gains}):
        mets = [mn for mn in present if any(gains[k].get(mn) for k in gains if (k[0], k[1]) == mt)]
        fig, axes = plt.subplots(1, len(mets), figsize=(3.2 * len(mets), 3.0), squeeze=False)
        series = defaultdict(list)
        for key in gains:
            if (key[0], key[1]) != mt or key[2] == "guidewin":
                continue
            if key[2] == "guide1":
                lab = f"guide1 lam {key[5]}"
            elif key[2] == "bon":
                lab = "bon n" + key[3].split("_n")[-1]
            elif key[2] == "mix":
                lab = "mix ->" + key[3].split("_")[1]  # x = k1 (bon step), one line per guidance step k2
            else:
                lab = key[2]
            series[lab].append(key)
        for ai, mn in enumerate(mets):
            ax = axes[0, ai]
            for lab in sorted(series):
                pts = sorted((k[4], *mean_ci(gains[k][mn])[:2]) for k in series[lab] if gains[k].get(mn))
                if pts:
                    xs, ys, es = zip(*pts)
                    ax.errorbar(xs, ys, yerr=es, marker="o", ms=3, lw=1.2, capsize=2, label=lab)
            ax.axhline(0, color="#888", lw=0.8, ls="--")
            ax.set_title(LABEL[mn], fontsize=9)
            ax.set_xlabel("steering step k", fontsize=8)
            ax.tick_params(labelsize=7)
        axes[0, 0].set_ylabel("gain over unsteered", fontsize=8)
        axes[0, -1].legend(fontsize=6, frameon=False, loc="best")
        fig.suptitle(f"exp32 {mt[0]} / steer: {mt[1]}", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"{mt[0]}_{mt[1]}.png"), dpi=150)
        plt.close(fig)
    rho_lines = resolved_variance(rows)
    if rho_lines:
        open(os.path.join(args.out, "resolved_variance.txt"), "w").write("\n".join(rho_lines))
    print("\n".join(lines[:200] + rho_lines))


def resolved_variance(rows):
    """rho_f(k) = 1 - E_items[Var(E | x_k)] / V from the stored candidate energies of the bon-8 rows (the paper's
    eq. resolved_variance with 8 re-noised completions). Two denominators: V_cond = E_items[Var(E | x_0)] (variance
    left given the prompt / class / measurement: what per-item steering can use) and V_marg = Var(E) over all k = 0
    candidates of all items (includes the across-item spread). tau_var = first k with rho_cond >= 0.5."""
    per = defaultdict(lambda: defaultdict(list))  # (model, task) -> k -> [list of candidate energies per item]
    for r in rows:
        if r["method"] == "bon" and r.get("cand_energies") and r["cond"].endswith("_n8"):
            per[(r["model"], r["task"])][int(r["k"])].append([float(x) for x in r["cand_energies"].split(";")])

    def var(v):
        m = sum(v) / len(v)
        return sum((x - m) ** 2 for x in v) / (len(v) - 1)

    out = []
    for mt in sorted(per):
        ks = sorted(per[mt])
        if 0 not in per[mt]:
            continue
        within = {k: sum(var(c) for c in per[mt][k]) / len(per[mt][k]) for k in ks}
        v_marg = var([e for c in per[mt][0] for e in c])
        rho_c = {k: 1 - within[k] / within[0] for k in ks}
        rho_m = {k: 1 - within[k] / v_marg for k in ks}
        tau = next((k for k in ks if rho_c[k] >= 0.5), None)
        out.append(f"\n## resolved variance {mt[0]} / {mt[1]} (n items {len(per[mt][0])}, tau_var(cond) = {tau})")
        out.append("k        " + " ".join(f"{k:6d}" for k in ks))
        out.append("rho_cond " + " ".join(f"{rho_c[k]:6.3f}" for k in ks))
        out.append("rho_marg " + " ".join(f"{rho_m[k]:6.3f}" for k in ks))
    return out


if __name__ == "__main__":
    main()
