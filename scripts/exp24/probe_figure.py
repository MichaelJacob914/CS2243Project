"""Probe-rule figure: mean regret (held-out episodes) of three ways to pick the select step k, on six Avoid settings.

Rules: k0 always (plain best-of-N), push-cal (per-policy push threshold D* from exp22), and the frozen two-probe rule
(exp24: N=16 at k0 vs push-cal's step on episodes 0-49; scored on episodes 50-399).
Point estimates are copied from the notes (sources below); 95 % bootstrap CIs are parsed from
figures/exp24/probe_rule_bootstrap.txt and figures/exp27/probe_rule_n16.txt.
    python scripts/exp24/probe_figure.py OUT"""

import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# (label, CI-file key, {rule: mean regret}, prospective?) -- means from exp_24 (seed 0 / seed 1 lines and the margin
# .02 table) and figures/exp27/probe_rule_n16.txt (MC critic, N <= 16).
SETTINGS = [
    ("attractor energy, seed 0", ("exp24", "attractor"), {"k0": .281, "push-cal": .044, "probe": .027}, False),
    ("attractor energy, seed 1", ("exp24", "seed1 attractor"), {"k0": .218, "push-cal": .054, "probe": .030}, False),
    ("collision-aware energy, seed 0", ("exp24", "aligned"), {"k0": .077, "push-cal": .149, "probe": .036}, False),
    ("collision-aware energy, seed 1", ("exp24", "seed1 aligned"), {"k0": .080, "push-cal": .141, "probe": .033},
     False),
    ("collision-aware, margin .02", ("exp24", "margin .02"), {"k0": .130, "push-cal": .077, "probe": .020}, True),
    ("critic of the frozen policy", ("exp27", "MC critic"), {"k0": .097, "push-cal": .051, "probe": .010}, True),
]
FILES = {"exp24": "figures/exp24/probe_rule_bootstrap.txt", "exp27": "figures/exp27/probe_rule_n16.txt"}
RULES = [("k0", "k0 always (best-of-N)", "#E69F00", "o"), ("push-cal", "push-cal only", "#CC79A7", "^"),
         ("probe", "two-probe rule", "#0072B2", "s")]
INK, MUTED, GRID = "#222222", "#6b6b6b", "#e4e4e4"


def cis(path, key):
    """{rule: (lo, hi)} from the line '<key>: 95% CI of mean regret: k0 [a, b], push-cal [c, d], probe [e, f]; ...'."""
    for line in open(path):
        if line.startswith(f"{key}: 95% CI"):
            return {r: tuple(map(float, re.search(rf"\b{re.escape(r)} \[([-.\d]+), ([-.\d]+)\]", line).groups()))
                    for r, _, _, _ in RULES}
    raise KeyError(f"{key} not in {path}")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    for i, (label, (src, key), means, prospective) in enumerate(SETTINGS):
        y = len(SETTINGS) - 1 - i
        ci = cis(FILES[src], key)
        for j, (r, _, c, m) in enumerate(RULES):
            yy = y + (j - 1) * 0.22
            ax.plot(ci[r], [yy, yy], color=c, linewidth=1.6, alpha=0.6)
            ax.scatter(means[r], yy, s=42, marker=m, color=c, edgecolor="white", linewidth=1, zorder=3)
        ax.text(means["probe"] + 0.012, y + 0.22, f"{means['probe']:.3f}", fontsize=7, color=INK, va="center")
    ax.set_yticks(range(len(SETTINGS)))
    ax.set_yticklabels([f"{s[0]}{'  (prospective)' if s[3] else ''}" for s in reversed(SETTINGS)], fontsize=8)
    ax.set_xlim(0, 0.32)
    ax.set_xlabel("mean regret on held-out episodes (success lost vs the best step; bars = 95 % CI)",
                  fontsize=8.5, color=INK)
    ax.set_title("Avoid: two cheap probes pick the select step (regret .010-.036)", fontsize=10, color=INK,
                 loc="left")
    handles = [plt.Line2D([], [], color=c, marker=m, linestyle="", markersize=7, markeredgecolor="white")
               for _, _, c, m in RULES]
    ax.legend(handles, [n for _, n, _, _ in RULES], fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "probe_rule.png"), dpi=170)


if __name__ == "__main__":
    main()
