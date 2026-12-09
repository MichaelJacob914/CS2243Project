"""exp29 summary: split the robomimic critic-select gain (exp28, beta 0) into re-noise gain + selection gain.

re-noise gain   = r<k> - base     (execute the step-k re-noised candidate, no critic; exp29)
selection gain  = b<k>:N - r<k>   (what choosing among N candidates adds on top)
All differences are paired by episode id (same reset seeds; can / square are bit-reproducible, transport is not:
its pairs are approximate). Base = exp29's rerun base, checked against exp28's.
Writes OUT/summary.txt, OUT/exp29.csv and OUT/renoise_vs_select.png.
    python scripts/exp29/summary.py OUT"""

import csv
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

S = "/n/netscratch/qianqian_lab/Lab/mgjacob"
EXP28 = {"can": ["can/b0/episodes.csv", "can/b0/n*/episodes.csv"],
         "square": ["square/b0/episodes.csv", "square/b0/n*/episodes.csv"],
         "transport": ["transport/n*/episodes.csv"]}
EXP29 = {"can": ["can"], "square": ["square"], "transport": ["transport_a", "transport_b"]}
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"
C_R, C_16, C_BEST = "#8c8c8c", "#0072B2", "#E69F00"


def read(paths):
    """{condition: {episode: success}}; the first file listing a condition wins."""
    out = {}
    for f in paths:
        rows = {}
        for r in csv.DictReader(open(f)):
            rows.setdefault(r["condition"], {})[int(r["episode"])] = int(r["success"])
        for c, v in rows.items():
            out.setdefault(c, v)
    return out


def diff(a, b):
    """Paired mean and se of a - b over shared episodes."""
    d = np.array([a[e] - b[e] for e in a if e in b], float)
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), len(d)


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    lines, rows = [], []
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.7))
    for ax, task in zip(axes, ("can", "square", "transport")):
        sel = read(sorted(p for pat in EXP28[task] for p in glob.glob(f"{S}/exp28/{pat}")))
        ren = read([f"{S}/exp29/{d}/episodes.csv" for d in EXP29[task] if os.path.exists(f"{S}/exp29/{d}/episodes.csv")])
        if "base" not in ren:  # still running
            lines.append(f"\n## {task}: exp29 not finished")
            ax.set_visible(False)
            continue
        base = ren["base"]
        old = sel.get("base")
        agree = np.mean([old[e] == base[e] for e in base if e in old]) if old else float("nan")
        lines.append(f"\n## {task}: base {np.mean(list(base.values())):.3f} ({len(base)} eps); exp28 base "
                     f"{np.mean(list(old.values())):.3f}, per-episode agreement {agree:.3f}")
        ks = sorted(int(c[1:]) for c in ren if c.startswith("r"))
        ns = sorted({int(c.split(":")[1]) for c in sel if c.startswith("b") and c != "base"})
        lines.append(" k   re-noise gain   " + "".join(f"{'sel N' + str(n):>16}" for n in ns) + "   (selection gain = b - r_k)")
        r_gain, s16, sbest = [], [], []
        for k in ks:
            rk = ren[f"r{k}"]
            g, se, _ = diff(rk, base)
            cells = []
            best = None
            for n in ns:
                c = f"b{k}:{n}"
                if c not in sel:
                    cells.append(f"{'-':>16}")
                    continue
                sg, sse, _ = diff(sel[c], rk)
                tot, _, _ = diff(sel[c], base)
                cells.append(f"{sg:+.3f}±{sse:.3f}".rjust(16))
                rows.append(dict(task=task, k=k, N=n, renoise_gain=round(g, 4), selection_gain=round(sg, 4),
                                 selection_se=round(sse, 4), total_gain=round(tot, 4)))
                if best is None or tot > best[0]:
                    best = (tot, n)
                if n == 16:
                    s16.append((k, tot))
            r_gain.append((k, g, se))
            if best:
                sbest.append((k, best[0]))
            lines.append(f"k{k:<3} {g:+.3f}±{se:.3f}  " + "".join(cells))
        tb = max((r for r in rows if r["task"] == task), key=lambda r: r["total_gain"])
        lines.append(f"best select cell k{tb['k']} N{tb['N']}: total {tb['total_gain']:+.3f} = re-noise "
                     f"{tb['renoise_gain']:+.3f} + selection {tb['selection_gain']:+.3f}")
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
        ax.grid(color=GRID, linewidth=0.7)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        kx = [k for k, _, _ in r_gain]
        ax.fill_between(kx, [g for _, g, _ in r_gain], [dict(sbest).get(k, np.nan) for k in kx], color=C_BEST,
                        alpha=0.12, linewidth=0)
        ax.errorbar(kx, [g for _, g, _ in r_gain], yerr=[se for _, _, se in r_gain], color=C_R, marker="o",
                    markersize=4, linewidth=2, capsize=2, label="re-noise only (no critic)")
        ax.plot(*zip(*s16), color=C_16, marker="s", markersize=4, linewidth=2, label="critic select, N=16")
        ax.plot(*zip(*sbest), color=C_BEST, marker="D", markersize=4, linewidth=2, label="critic select, best N")
        ax.set_title(f"robomimic {task}", fontsize=9.5, color=INK, loc="left")
        ax.set_xlabel("step k", fontsize=8.5, color=INK)
        ax.set_xticks(kx)
    axes[0].set_ylabel("success gain over base", fontsize=8.5, color=INK)
    fig.legend(*axes[0].get_legend_handles_labels(), fontsize=8, frameon=False, loc="lower center", ncol=3)
    fig.suptitle("How much of the select gain is re-noising alone? Shaded = what the critic's choice adds",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(os.path.join(out, "renoise_vs_select.png"), dpi=170)
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(out, "exp29.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
