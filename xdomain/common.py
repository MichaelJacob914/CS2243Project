"""Shared measurement, file format and figures for the cross-domain "when to steer" experiments
(motion/, geometry_framediff/, sequence_dirichlet_fm/). Pure numpy + matplotlib, no domain code.

Stage 1, decision windows (no steering). Two measurements per feature f, both on the frozen model:
  open fraction O_f(k)   the team's estimator (scripts/exp14/windows.py, "plan" form): take P finished samples,
                         re-noise each to the input of sampling step k with the model's own forward process,
                         regenerate M times, and compare the spread of f among the regenerations of one sample
                         with the spread of f among fresh samples:
                             O = mean_i Var_j f_ij / Var_fresh f          (ddof 1; vector features: sum over dims)
                         O near 1: f is still open at step k. O near 0: f is already decided.
                         The same number computed on a structure-free null model (same marginal statistics, same
                         forward process) shows what the noise schedule alone produces.
  chain agreement A_f(k) how well f of the clean estimate x0_hat at step k of an ordinary sampling run predicts
                         f of the finished sample (squared Pearson r across samples; the spec's form).
  midpoint               first step fraction at which the decided fraction 1 - O crosses 0.5.

Stage 2, steering sweep. One row per (goal, arm, window start, strength) with seed-matched means; see `sweep_row`.

Files: windows.json, sweep.json (see `windows_payload`, `sweep_payload`), windows.png, sweep.png.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # validated categorical order (light surface)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#b9d4f5", "#7fb1ec", "#4a8fe3", "#257de0", "#165bab", "#0d3d76"]   # one hue, light to dark (strength)


# ---------------------------------------------------------------------------------------------------------------
# Stage 1 estimators
# ---------------------------------------------------------------------------------------------------------------
def _as3(a):
    a = np.asarray(a, dtype=np.float64)
    return a[..., None] if a.ndim == 2 else a


def open_fraction(f_regen, f_fresh, n_boot: int = 200, seed: int = 0):
    """f_regen: (P, M) or (P, M, d) feature of regeneration j of base sample i. f_fresh: (N,) or (N, d).
    Returns (O, lo, hi): point estimate and a 90 % bootstrap interval over base samples. NaN entries are skipped
    (a base sample needs at least 2 finite regenerations)."""
    fr = _as3(f_regen)
    ff = np.asarray(f_fresh, dtype=np.float64)
    ff = ff[:, None] if ff.ndim == 1 else ff
    total = float(np.nansum(np.nanvar(ff, axis=0, ddof=1)))
    ok = np.isfinite(fr).all(-1)                                   # (P, M)
    within = np.full(fr.shape[0], np.nan)
    for i in range(fr.shape[0]):
        if ok[i].sum() >= 2:
            within[i] = np.var(fr[i, ok[i]], axis=0, ddof=1).sum()
    good = within[np.isfinite(within)]
    if total <= 0 or good.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = [good[rng.integers(0, good.size, good.size)].mean() / total for _ in range(n_boot)]
    return float(good.mean() / total), float(np.quantile(boots, 0.05)), float(np.quantile(boots, 0.95))


def chain_agreement(f_chain, f_final):
    """f_chain: (N, K) feature of x0_hat at each step; f_final: (N,). Squared Pearson r per step (NaN-aware)."""
    fc, fz = np.asarray(f_chain, dtype=np.float64), np.asarray(f_final, dtype=np.float64)
    out = np.full(fc.shape[1], np.nan)
    for k in range(fc.shape[1]):
        m = np.isfinite(fc[:, k]) & np.isfinite(fz)
        if m.sum() >= 8 and fc[m, k].std() > 1e-12 and fz[m].std() > 1e-12:
            out[k] = np.corrcoef(fc[m, k], fz[m])[0, 1] ** 2
    return out


def midpoint(step_frac, decided, level: float = 0.5) -> float:
    """First step fraction where `decided` (rising curve) reaches `level`, linear interpolation.
    Returns step_frac[0] when the curve starts above the level and NaN when it never gets there."""
    x, y = np.asarray(step_frac, dtype=np.float64), np.asarray(decided, dtype=np.float64)
    m = np.isfinite(y)
    x, y = x[m], y[m]
    if x.size == 0:
        return float("nan")
    if y[0] >= level:
        return float(x[0])
    for i in range(1, x.size):
        if y[i] >= level:
            return float(x[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (x[i] - x[i - 1]))
    return float("nan")


def window_feature(step_frac, open_frac, open_lo=None, open_hi=None, open_null=None, agreement=None,
                   agreement_frac=None, scale: str = "", label: str = "", fresh_var=None, note: str = "") -> dict:
    """One feature's entry for windows.json."""
    d = {"label": label, "scale": scale, "open": list(open_frac),
         "midpoint": midpoint(step_frac, 1.0 - np.asarray(open_frac, dtype=np.float64))}
    if open_lo is not None:
        d["open_lo"], d["open_hi"] = list(open_lo), list(open_hi)
    if open_null is not None:
        d["open_null"] = list(open_null)
        d["midpoint_null"] = midpoint(step_frac, 1.0 - np.asarray(open_null, dtype=np.float64))
        d["earliness"] = d["midpoint_null"] - d["midpoint"]       # > 0: decided earlier than the null
    if agreement is not None:
        d["agreement"] = list(agreement)
        d["agreement_step_frac"] = list(agreement_frac if agreement_frac is not None else step_frac)
    if fresh_var is not None:
        d["fresh_var"] = float(fresh_var)
    if note:
        d["note"] = note
    return d


def windows_payload(domain: str, model: str, n_steps: int, step_frac, features: dict, meta: dict) -> dict:
    return {"domain": domain, "model": model, "n_steps": int(n_steps), "step_frac": list(step_frac),
            "features": features, "meta": meta}


# ---------------------------------------------------------------------------------------------------------------
# Stage 2 rows
# ---------------------------------------------------------------------------------------------------------------
def sweep_row(goal: str, arm: str, k_frac, width_frac, scale, metrics: dict, **extra) -> dict:
    """arm: 'window' (steering active on [k_frac, k_frac + width_frac) of the chain), 'all' (every step, the
    field's default) or 'none'. metrics: name -> per-sample array over the SAME seeds; stored as mean / sem / n."""
    row = {"goal": goal, "arm": arm, "k_frac": k_frac, "width_frac": width_frac, "scale": scale}
    for name, v in metrics.items():
        v = np.asarray(v, dtype=np.float64).ravel()
        m = np.isfinite(v)
        row[name] = float(v[m].mean()) if m.any() else float("nan")
        row[name + "_sem"] = float(v[m].std(ddof=1) / math.sqrt(m.sum())) if m.sum() > 1 else float("nan")
        row[name + "_n"] = int(m.sum())
    row.update(extra)
    return row


def sweep_payload(domain: str, model: str, n_steps: int, goals: dict, rows: list, meta: dict) -> dict:
    """goals: name -> {"target": metric, "target_label": str, "drift": [metrics], "validity": [metrics],
    "higher_is_better": bool (for the target metric), "scale": "coarse" | "mid"}."""
    return {"domain": domain, "model": model, "n_steps": int(n_steps), "goals": goals, "rows": rows, "meta": meta}


def matched_frontier(rows, goal: str, target: str, other: str, level: float) -> dict:
    """Strength-matched comparison: for every window start, the value of `other` (a drift or validity metric) at
    the strength where `target` equals `level`, interpolated along the strength sweep. Windows that never reach
    the level get NaN. Returns {k_frac or 'all': value}."""
    out = {}
    keys = sorted({("all" if r["arm"] == "all" else r["k_frac"]) for r in rows
                   if r["goal"] == goal and r["arm"] in ("window", "all")}, key=lambda k: (k == "all", k if k != "all" else 0))
    for key in keys:
        rs = sorted((r for r in rows if r["goal"] == goal and
                     ((key == "all" and r["arm"] == "all") or (r["arm"] == "window" and r["k_frac"] == key))),
                    key=lambda r: r["scale"])
        rs = [r for r in rows if r["goal"] == goal and r["arm"] == "none"][:1] + rs   # zero strength, shared by all
        t = np.array([np.nan if r.get(target) is None else r[target] for r in rs], dtype=np.float64)
        o = np.array([np.nan if r.get(other) is None else r[other] for r in rs], dtype=np.float64)
        val = float("nan")
        for i in range(1, len(rs)):
            lo, hi = sorted((t[i - 1], t[i]))
            if np.isfinite([t[i - 1], t[i], o[i - 1], o[i]]).all() and lo <= level <= hi and t[i] != t[i - 1]:
                w = (level - t[i - 1]) / (t[i] - t[i - 1])
                val = float(o[i - 1] + w * (o[i] - o[i - 1]))
                break
        out[str(key)] = val
    return out


# ---------------------------------------------------------------------------------------------------------------
# files
# ---------------------------------------------------------------------------------------------------------------
def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def save_json(path: str, payload: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(_clean(payload), f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------
# figures (static PNG; one y-axis per panel; colour = feature in fixed order, or strength on one hue)
# ---------------------------------------------------------------------------------------------------------------
def _axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)


def plot_windows(payload: dict, path: str, max_features: int = 5) -> None:
    """Decided fraction 1 - O against the sampling step, one colour per feature (solid = model, dashed = null),
    and, when present, the chain agreement in a second panel with the same colours."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x = np.asarray(payload["step_frac"], dtype=np.float64)
    feats = list(payload["features"].items())[:max_features]
    has_agree = any("agreement" in f for _, f in feats)
    fig, axs = plt.subplots(1, 2 if has_agree else 1, figsize=(11 if has_agree else 6.2, 3.8), squeeze=False)
    ax = axs[0, 0]
    for (name, f), c in zip(feats, SLOTS):
        y = 1.0 - np.array([np.nan if v is None else v for v in f["open"]], dtype=np.float64)
        ax.plot(x, y, color=c, linewidth=2, marker="o", markersize=3.5, label=f.get("label") or name)
        if "open_null" in f:
            yn = 1.0 - np.array([np.nan if v is None else v for v in f["open_null"]], dtype=np.float64)
            ax.plot(x, yn, color=c, linewidth=1.3, linestyle=(0, (4, 3)))
    ax.axhline(0.5, color=INK2, linewidth=0.8)
    ax.set_ylim(-0.05, 1.05)
    _axes(ax, "sampling step / number of steps (0 = pure noise)", "decided fraction, 1 - open fraction")
    ax.set_title(f"{payload['domain']}: when each feature is decided\n(dashed = structure-free null)",
                 color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    if has_agree:
        ax = axs[0, 1]
        for (name, f), c in zip(feats, SLOTS):
            if "agreement" in f:
                ya = np.array([np.nan if v is None else v for v in f["agreement"]], dtype=np.float64)
                ax.plot(np.asarray(f["agreement_step_frac"], dtype=np.float64), ya, color=c, linewidth=2,
                        label=f.get("label") or name)
        ax.set_ylim(-0.05, 1.05)
        _axes(ax, "sampling step / number of steps", "r squared, clean estimate vs finished sample")
        ax.set_title("ordinary sampling runs:\nhow early the clean estimate predicts the outcome",
                     color=INK, fontsize=10, loc="left")
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sweep(payload: dict, path: str) -> None:
    """One row of panels per goal: target metric, first drift metric, first validity metric against the window
    start, one line per strength (light to dark = weak to strong). Horizontal dashed lines: the every-step arm at
    the same strength. Grey line: no steering."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    goals = payload["goals"]
    fig, axs = plt.subplots(len(goals), 3, figsize=(14, 3.6 * len(goals)), squeeze=False)
    for gi, (goal, g) in enumerate(goals.items()):
        rows = [r for r in payload["rows"] if r["goal"] == goal]
        scales = sorted({r["scale"] for r in rows if r["arm"] == "window"})
        shades = [SEQ[int(round(i * (len(SEQ) - 1) / max(len(scales) - 1, 1)))] for i in range(len(scales))]
        panels = [(g["target"], g.get("target_label", g["target"])), (g["drift"][0], g["drift"][0]),
                  (g["validity"][0], g["validity"][0])]
        for pi, (metric, label) in enumerate(panels):
            ax = axs[gi, pi]
            for s, c in zip(scales, shades):
                rs = sorted((r for r in rows if r["arm"] == "window" and r["scale"] == s), key=lambda r: r["k_frac"])
                ax.plot([r["k_frac"] for r in rs], [np.nan if r.get(metric) is None else r.get(metric) for r in rs],
                        color=c, linewidth=2, marker="o", markersize=3.5, label=f"strength {s:g}")
                for r in rows:
                    if r["arm"] == "all" and r["scale"] == s and r.get(metric) is not None:
                        ax.axhline(r[metric], color=c, linewidth=1.1, linestyle=(0, (4, 3)))
            for r in rows:
                if r["arm"] == "none" and r.get(metric) is not None:
                    ax.axhline(r[metric], color=INK2, linewidth=1.1)
            _axes(ax, "window start / number of steps", label)
            if pi == 0:
                ax.set_title(f"{payload['domain']} | goal: {goal}  (dashed = every step, grey = no steering)",
                             color=INK, fontsize=10, loc="left")
            if pi == 2:                                            # legend outside the plot area, right of the row
                ax.legend(frameon=False, fontsize=7.5, labelcolor=INK, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
