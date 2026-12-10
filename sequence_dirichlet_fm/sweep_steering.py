"""Stage 2 for Dirichlet FM on Fly Brain enhancers: the same steering, acting at different steps.

Every arm starts from the SAME initial Dirichlet noise (one fixed set of N seeds) and differs only in the Euler
steps at which the steering acts: a window [k, k + 0.1) of the 99 steps for k = 0.0 ... 0.9, every step ('all',
the paper's default), or never ('none'). Outside the window the model runs unconditionally ("no class" token).

Goal gc_plus_0.10 (global feature): raise the GC fraction by 0.10 above the seed's own unsteered sequence.
    Mechanism: upstream's classifier guidance (score added to the model's score, converted back to probabilities)
    with the classifier's log-probability replaced by  log p = -(GC(p_hat(x)) - target)^2 / (2 * 0.02^2),
    GC of the model's predicted clean probabilities, gradient taken through the network w.r.t. the state x.
    Strength multiplies that gradient. The guided probabilities are projected onto the simplex as upstream does.
    Upstream's conversion moves the probabilities by gradient / (alpha - 1): the same strength is about 10^4 times
    stronger at step 0 than at step 1 and 100 times stronger at step 1 than at the last step, and it saturates
    (projection) early on. Hence a wide strength grid, and a second goal with that factor removed:
Goal gc_plus_0.10_flat: same objective, p' = p + strength * x (s - <x, s>), the same move in probability at every
    step (our variant, not upstream), so that "when" is not confounded with upstream's built-in schedule.
Goal class<c>_cfg (composite feature): the paper's classifier-free guidance toward class c, probability addition
    p = g p_cond + (1 - g) p_uncond; strength = g (the paper uses 3 for its table and up to 20 in the class study).
    class_cfg = the four classes pooled.
The released files contain no classifier trained on noisy inputs for Fly Brain, so the repo's classifier guidance
toward a class cannot be run without training one; it is not part of this sweep.

Metrics. target: fraction of the requested GC change achieved (0 = unsteered, 1 = target reached) / probability of
the target class under the clean classifier. drift: normalised Hamming distance to the same seed's unsteered
sequence (plus change of predicted class and GC). validity: 4-mer and 6-mer Jensen-Shannon divergence against the
validation split, Frechet distance (FBD, upstream's formula and embedding) to the test split, and for the class
goals FBD and 6-mer divergence to the training sequences of the target class.

Run:  python -I sequence_dirichlet_fm/sweep_steering.py --repo <clone> --workdir <workdir> --data <pkl> --out <dir>
One file per arm is kept under <out>/arms and reused, so a restarted job continues where it stopped.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))

import numpy as np
import torch
import torch.nn.functional as F

import assets
import dfm
import observables as ob
from xdomain import common as C

GC_SHIFT, GC_SIGMA = 0.10, 0.02


def floats(s):
    return [float(v) for v in s.split(",") if v]


def main():
    ap = assets.add_args(argparse.ArgumentParser())
    ap.add_argument("--n", type=int, default=1000, help="seeds per arm")
    ap.add_argument("--goals", default="gc,gcflat,cfg")
    ap.add_argument("--classes", default=",".join(str(c) for c in dfm.TARGET_CLASSES))
    ap.add_argument("--gc-strengths", type=floats, default=[1e-4, 1e-3, 1e-2, 0.1, 1.0, 4.0, 16.0, 256.0])
    ap.add_argument("--gcflat-strengths", type=floats, default=[0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    ap.add_argument("--cfg-strengths", type=floats, default=[1.0, 3.0, 9.0, 27.0, 81.0])
    ap.add_argument("--k-fracs", type=floats, default=[i / 10 for i in range(10)])
    ap.add_argument("--width", type=float, default=0.1)
    ap.add_argument("--interval-strengths", type=floats, default=[3.0, 9.0],
                    help="classifier-free guidance switched on before / from step fraction x (empty = skip)")
    ap.add_argument("--paper-check", type=int, default=0, help="N > 0: reproduce the paper's FBD rows on N test labels")
    args = ap.parse_args()
    results = args.results or args.out
    os.makedirs(os.path.join(args.out, "arms"), exist_ok=True)
    os.makedirs(results, exist_ok=True)
    t_start = time.time()

    fm, clf, data = assets.load(args)
    train_seq, train_cls = data["train"]
    val_seq, test_seq, test_cls = data["valid"][0], data["test"][0], data["test"][1]
    L, T, N = train_seq.shape[1], fm.n_steps, args.n
    classes = [int(c) for c in args.classes.split(",") if c]
    goals_on = set(args.goals.split(","))

    # ---- references ----
    ref = {"k4_val": ob.kmer_dist(val_seq, 4), "k6_val": ob.kmer_dist(val_seq, 6), "emb_test": clf(test_seq)[1]}
    for c in classes:
        tc = train_seq[train_cls == c]
        ref[f"emb_c{c}"] = clf(tc)[1]
        ref[f"k6_c{c}"] = ob.kmer_dist(tc, 6)
        ref[f"n_c{c}"] = int(len(tc))
    print(f"device {args.device}, N {N}, {T} steps; class sizes (train) {[ref[f'n_c{c}'] for c in classes]}", flush=True)

    # ---- the paper's own numbers, same sampler ----
    paper = None
    if args.paper_check > 0:
        n = min(args.paper_check, len(test_seq))
        g2 = torch.Generator().manual_seed(args.seed + 7)
        xp = fm.prior(n, L, g2)
        labels = torch.as_tensor(test_cls[:n]).long().to(fm.device)
        every = frozenset(range(T))
        paper = {"n": n, "reference": "test split, all sequences; class labels of the first n test sequences"}
        for tag, steer_fn in (("cfg3_all_classes", lambda sl: dfm.Steer("cfg", every, 3.0, labels[sl])),
                              ("cfg0_all_classes", lambda sl: dfm.Steer("cfg", every, 0.0, labels[sl])),
                              ("unconditional", None)):
            seq, _ = fm.sample_batched(xp, args.batch, steer_fn=steer_fn)
            lp, emb = clf(seq.numpy())
            paper[tag] = {"fbd_test": ob.frechet(emb, ref["emb_test"]),
                          "fbd_upstream_formula": float(fm.fu.get_wasserstein_dist(emb, ref["emb_test"])),
                          "label_accuracy": float((lp.argmax(1) == test_cls[:n]).mean()),
                          "label_prob": float(np.exp(lp[np.arange(n), test_cls[:n]]).mean())}
            print("paper check", tag, paper[tag], flush=True)
        lp_t, _ = clf(test_seq)
        paper["test_data"] = {"label_accuracy": float((lp_t.argmax(1) == test_cls).mean()),
                              "fbd_first_half_vs_second_half": ob.frechet(ref["emb_test"][::2], ref["emb_test"][1::2])}
        print("paper check test data", paper["test_data"], flush=True)

    # ---- the fixed seeds and the unsteered samples ----
    gen = torch.Generator().manual_seed(args.seed)
    x0 = fm.prior(N, L, gen)

    def arm_file(name):
        return os.path.join(args.out, "arms", name + ".npy")

    def run_arm(name, steer_fn):
        """Finished sequences (N, L) uint8 of one arm, from its file when it exists."""
        f = arm_file(name)
        if os.path.exists(f):
            return np.load(f)
        t0 = time.time()
        seq, _ = fm.sample_batched(x0, args.batch, steer_fn=steer_fn)
        seq = seq.numpy().astype(np.uint8)
        np.save(f + ".tmp.npy", seq)
        os.replace(f + ".tmp.npy", f)
        print(f"  ran {name} in {time.time() - t0:.1f} s", flush=True)
        return seq

    base = run_arm("none", None)
    base_lp, base_emb = clf(base)
    base_gc = ob.gc_hard(base)
    base_pred = base_lp.argmax(1)
    gc_target = torch.as_tensor(base_gc + GC_SHIFT, dtype=torch.float32, device=fm.device)

    def evaluate(seq, cls=None):
        """Per-sample metrics (dict of arrays) and pooled metrics (dict of floats) of one arm."""
        lp, emb = clf(seq)
        gc = ob.gc_hard(seq)
        per = {"hamming": ob.hamming(seq, base), "gc_gain": (gc - base_gc) / GC_SHIFT,
               "gc_abs_err": np.abs(gc - base_gc - GC_SHIFT), "gc_drift": np.abs(gc - base_gc),
               "class_changed": (lp.argmax(1) != base_pred).astype(np.float64)}
        pooled = {"jsd4": ob.jsd(ob.kmer_dist(seq, 4), ref["k4_val"]), "jsd6": ob.jsd(ob.kmer_dist(seq, 6), ref["k6_val"]),
                  "fbd_all": ob.frechet(emb, ref["emb_test"]), "fbd_base": ob.frechet(emb, base_emb),
                  "gc_rmse": float(np.sqrt(((gc - base_gc - GC_SHIFT) ** 2).mean())), "gc_mean": float(gc.mean())}
        if cls is not None:
            per["target_prob"] = np.exp(lp[:, cls])
            per["target_acc"] = (lp.argmax(1) == cls).astype(np.float64)
            per["target_logp_gain"] = lp[:, cls] - base_lp[:, cls]
            pooled["fbd_target"] = ob.frechet(emb, ref[f"emb_c{cls}"])
            pooled["jsd6_target"] = ob.jsd(ob.kmer_dist(seq, 6), ref[f"k6_c{cls}"])
        return per, pooled

    rows, per_class_rows, goals, per_class_goals = [], [], {}, {}
    interval_rows, interval_goals = [], {}
    arms = [("window", k, args.width, dfm.window_steps(T, k, args.width)) for k in args.k_fracs]
    arms.append(("all", None, 1.0, frozenset(range(T))))

    # ---- goal: GC + 0.10 (upstream conversion, and the variant without its 1 / (alpha - 1) factor) ----
    def gc_logp_for(sl):
        tgt = gc_target[sl]

        def logp(x, alpha):
            p = F.softmax(fm.logits(x, alpha, None), -1)
            return -((ob.gc_soft(p) - tgt) ** 2) / (2 * GC_SIGMA ** 2)
        return logp

    for key, goal, flat, strengths in (("gc", "gc_plus_0.10", False, args.gc_strengths),
                                       ("gcflat", "gc_plus_0.10_flat", True, args.gcflat_strengths)):
        if key not in goals_on:
            continue
        goals[goal] = {"target": "gc_gain", "target_label": "GC change achieved / requested (+0.10)",
                       "higher_is_better": True, "feature": "gc", "scale": "coarse",
                       "drift": ["hamming", "class_changed"], "validity": ["jsd6", "jsd4", "fbd_all", "fbd_base"],
                       "mechanism": "log p = -(GC(p_hat(x)) - target)^2 / (2 sigma^2), sigma %g, gradient through the network; " % GC_SIGMA
                                    + ("p' = p + strength * x (s - <x, s>) (no time factor; ours)" if flat else
                                       "upstream conversion p' = p + strength * x (s - <x, s>) / (alpha - 1 + 1e-4)")
                                    + "; projected onto the simplex"}
        per, pooled = evaluate(base)
        rows.append(C.sweep_row(goal, "none", None, 0.0, 0.0, per, **pooled))
        for arm, k, w, steps in arms:
            for s in strengths:
                name = f"{key}_{'all' if arm == 'all' else f'w{round(k * 100):02d}'}_s{s:g}"
                seq = run_arm(name, lambda sl, steps=steps, s=s: dfm.Steer("grad", steps, s, None, gc_logp_for(sl), flat))
                per, pooled = evaluate(seq)
                rows.append(C.sweep_row(goal, arm, k, w, s, per, **pooled))
                r = rows[-1]
                print(f"{name:20s} gain {r['gc_gain']:+.3f}  hamming {r['hamming']:.3f}  class changed {r['class_changed']:.2f}"
                      f"  jsd6 {r['jsd6']:.4f}  fbd {r['fbd_all']:.2f}", flush=True)

    # ---- goal: class conditioning by classifier-free guidance ----
    if "cfg" in goals_on:
        pooled_keys = ("jsd4", "jsd6", "fbd_all", "fbd_base", "fbd_target", "jsd6_target")
        acc = {}                                           # (arm, k, w, s) -> list over classes of (per, pooled)
        for c in classes:
            goal = f"class{c}_cfg"
            per_class_goals[goal] = {"target": "target_prob", "target_label": f"probability of class {c}",
                                     "higher_is_better": True, "feature": f"logp_class{c}", "scale": "mid",
                                     "drift": ["hamming", "gc_drift"], "validity": ["fbd_target", "jsd6_target", "fbd_all", "jsd6"],
                                     "n_reference_target": ref[f"n_c{c}"]}
            cls_vec = torch.full((N,), c, dtype=torch.long, device=fm.device)
            per, pooled = evaluate(base, c)
            per_class_rows.append(C.sweep_row(goal, "none", None, 0.0, 0.0, per, **pooled))
            acc.setdefault(("none", None, 0.0, 0.0), []).append((per, pooled))
            for arm, k, w, steps in arms:
                for s in args.cfg_strengths:
                    name = f"cfg{c}_{'all' if arm == 'all' else f'w{round(k * 100):02d}'}_s{s:g}"
                    seq = run_arm(name, lambda sl, steps=steps, s=s: dfm.Steer("cfg", steps, s, cls_vec[sl]))
                    per, pooled = evaluate(seq, c)
                    per_class_rows.append(C.sweep_row(goal, arm, k, w, s, per, **pooled))
                    acc.setdefault((arm, k, w, s), []).append((per, pooled))
                    r = per_class_rows[-1]
                    print(f"{name:16s} p(target) {r['target_prob']:.3f}  acc {r['target_acc']:.2f}  hamming {r['hamming']:.3f}"
                          f"  fbd_target {r['fbd_target']:.1f}  fbd_all {r['fbd_all']:.1f}", flush=True)
        goals["class_cfg"] = {"target": "target_prob", "target_label": "probability of the target class",
                              "higher_is_better": True, "feature": "class_logp", "scale": "mid", "classes": classes,
                              "drift": ["hamming", "gc_drift"], "validity": ["fbd_target", "jsd6_target", "fbd_all", "jsd6"],
                              "mechanism": "classifier-free guidance, probability addition p = g p_cond + (1 - g) p_uncond inside the "
                                           "window, unconditional outside; strength = g"}
        for (arm, k, w, s), items in acc.items():
            per = {m: np.concatenate([p[m] for p, _ in items]) for m in items[0][0]}
            pooled = {m: float(np.mean([q[m] for _, q in items])) for m in pooled_keys}
            rows.append(C.sweep_row("class_cfg", arm, k, w, s, per, **pooled))

        # Which part of the every-step default does the work? Guidance on only before x ("prefix") or only from
        # x on ("suffix"), x = 0.1 ... 0.9, at the paper's strength and one stronger. Kept apart from the
        # window sweep (different widths); k_frac holds x in both families.
        if args.interval_strengths:
            fam = {"prefix": "class_cfg, guidance on before x", "suffix": "class_cfg, guidance on from x"}
            acc_i = {}
            for c in classes:
                cls_vec = torch.full((N,), c, dtype=torch.long, device=fm.device)
                for kind in fam:
                    for x in [i / 10 for i in range(1, 10)]:
                        steps = frozenset(i for i in range(T) if (i / T < x - 1e-9) == (kind == "prefix"))
                        for s in args.interval_strengths:
                            name = f"cfg{c}_{kind}{round(x * 100):02d}_s{s:g}"
                            seq = run_arm(name, lambda sl, steps=steps, s=s: dfm.Steer("cfg", steps, s, cls_vec[sl]))
                            acc_i.setdefault((kind, x, s), []).append(evaluate(seq, c))
                    for key in [k for k in acc if k[0] in ("all", "none")]:      # same reference arms in both families
                        if key[0] == "none" or key[3] in args.interval_strengths:
                            acc_i.setdefault((kind,) + key, []).append(acc[key][classes.index(c)])
            for key, items in acc_i.items():
                per = {m: np.concatenate([p[m] for p, _ in items]) for m in items[0][0]}
                pooled = {m: float(np.mean([q[m] for _, q in items])) for m in pooled_keys}
                if len(key) == 3:
                    kind, x, s = key
                    interval_rows.append(C.sweep_row(fam[kind], "window", x, x if kind == "prefix" else 1.0 - x, s,
                                                     per, n_guided_steps=sum((i / T < x - 1e-9) == (kind == "prefix") for i in range(T)), **pooled))
                else:
                    kind, arm, k, w, s = key
                    interval_rows.append(C.sweep_row(fam[kind], arm, k, w, s, per, **pooled))
            for kind, g in fam.items():
                interval_goals[g] = dict(goals["class_cfg"], mechanism="classifier-free guidance (probability addition) on "
                                         + ("steps before x only" if kind == "prefix" else "steps from x to the end only")
                                         + "; x is stored as k_frac")
            for r in sorted((r for r in interval_rows if r["arm"] == "window"), key=lambda r: (r["goal"], r["scale"], r["k_frac"])):
                print(f"{r['goal']:34s} x {r['k_frac']:.1f} g {r['scale']:g}  p(target) {r['target_prob']:.3f}  hamming {r['hamming']:.3f}"
                      f"  fbd_target {r['fbd_target']:.1f}", flush=True)

    # ---- files ----
    matched = {}
    for goal, g in goals.items():
        levels = (0.25, 0.5, 0.75, 1.0) if goal.startswith("gc") else (0.05, 0.1, 0.2, 0.4)
        matched[goal] = {str(lv): {m: C.matched_frontier(rows, goal, g["target"], m, lv) for m in g["drift"] + g["validity"]}
                         for lv in levels}
    meta = assets.describe(fm, data)
    meta.update({"n_seeds": N, "seed": args.seed, "width_frac": args.width, "gc_shift": GC_SHIFT, "gc_sigma": GC_SIGMA,
                 "window_steps": {f"{k:g}": sorted(dfm.window_steps(T, k, args.width)) for k in args.k_fracs},
                 "outside_window": "unconditional ('no class' token)",
                 "last_step_rule": "the finished sequence is the argmax of the last step's logits; with classifier-free "
                                   "guidance active at the last step these are the class-conditional logits (upstream)",
                 "gradient_guidance_leverage": "p' = p + x (s - <x, s>) / (alpha - 1 + 1e-4): the same gradient moves the "
                                               "probabilities 1 / (alpha - 1) as much, i.e. far more at early steps",
                 "no_noisy_classifier_released": True, "references": {"jsd": "validation split", "fbd_all": "test split",
                                                                    "fbd_target / jsd6_target": "training sequences of the target class",
                                                                    "fbd_base": "this run's unsteered sequences"},
                 "matched_strength": matched, "paper_check": paper, "nan_cfactor": fm.nan_cfactor,
                 "simplex_projections": fm.projections, "seconds": round(time.time() - t_start, 1)})
    payload = C.sweep_payload("Enhancer DNA", "Dirichlet FM (Stark et al. 2024), released Fly Brain weights", T, goals, rows, meta)
    payload["per_class"] = {"goals": per_class_goals, "rows": per_class_rows}
    payload["intervals"] = {"goals": interval_goals, "rows": interval_rows}
    C.save_json(os.path.join(results, "sweep.json"), payload)
    if rows:
        C.plot_sweep(payload, os.path.join(results, "sweep.png"))
    if per_class_rows:
        C.plot_sweep(dict(payload, goals=per_class_goals, rows=per_class_rows), os.path.join(results, "sweep_per_class.png"))
    if interval_rows:
        C.plot_sweep(dict(payload, goals=interval_goals, rows=interval_rows), os.path.join(results, "sweep_intervals.png"))
    print(f"done in {time.time() - t_start:.0f} s -> {results}/sweep.json", flush=True)


if __name__ == "__main__":
    main()
