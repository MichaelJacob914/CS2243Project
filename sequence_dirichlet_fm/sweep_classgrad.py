"""Class steering of the Fly Brain model by GRADIENT guidance through the clean classifier: a nonlinear target.

Why: in FrameDiff and the gait model, gradient guidance on a nonlinear feature of the model's clean estimate goes
the wrong way before that feature is decided. In this model the GC goal (a LINEAR feature of the predicted
probabilities) shows no such effect. This script puts a nonlinear target into the same model, with the same seeds,
windows and guidance conversion as the GC goal (sweep_steering.py, flat variant), to see which pattern it follows.

Two forms of the objective log q(class c | clean estimate), q = the paper's clean-sequence classifier:
  mean     the classifier reads the predicted probabilities themselves (an "average sequence": each position is a
           mixture of bases). This is the usual form of guidance through a clean estimate.
  sampled  the classifier reads R actual sequences drawn position by position from the predicted probabilities
           (gradient by the straight-through rule) and the log-probabilities are averaged. The classifier then
           only ever sees real sequences, as in its training.
If the wrong-way effect comes from applying a nonlinear feature to an average, `mean` should show it at early
windows and `sampled` should not.

Outputs: <results>/sweep_classgrad_<form>.json (+ png), per-arm files under <out>/arms. Resumes.
Run:  python -I sequence_dirichlet_fm/sweep_classgrad.py --repo ... --workdir ... --data ... --out <dir> --form mean
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import numpy as np
import torch
import torch.nn.functional as F

import assets
import dfm
import observables as ob
from xdomain import common as C


class SoftEmbed(torch.nn.Module):
    """The classifier's base embedding, also for probabilities: (B, L, 4) floats -> expected embedding."""

    def __init__(self, emb: torch.nn.Embedding):
        super().__init__()
        self.emb = emb

    def forward(self, seq):
        return seq @ self.emb.weight if seq.is_floating_point() else self.emb(seq)


def floats(s):
    return [float(v) for v in s.split(",") if v]


def main():
    ap = assets.add_args(argparse.ArgumentParser())
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--form", required=True, choices=("mean", "sampled"))
    ap.add_argument("--draws", type=int, default=4, help="sequences drawn per guided step (form 'sampled')")
    ap.add_argument("--classes", default=",".join(str(c) for c in dfm.TARGET_CLASSES))
    ap.add_argument("--strengths", type=floats, default=[1.0, 10.0, 100.0, 1000.0, 10000.0])
    ap.add_argument("--k-fracs", type=floats, default=[i / 10 for i in range(10)])
    ap.add_argument("--width", type=float, default=0.1)
    args = ap.parse_args()
    results = args.results or args.out
    os.makedirs(os.path.join(args.out, "arms"), exist_ok=True)
    os.makedirs(results, exist_ok=True)
    t_start = time.time()

    fm, clf, data = assets.load(args)
    clf.net.linear = SoftEmbed(clf.net.linear)                    # hard sequences still take the same path as before
    train_seq, train_cls = data["train"]
    val_seq, test_seq = data["valid"][0], data["test"][0]
    L, T, N = train_seq.shape[1], fm.n_steps, args.n
    classes = [int(c) for c in args.classes.split(",") if c]
    ref = {"k6_val": ob.kmer_dist(val_seq, 6), "emb_test": clf(test_seq)[1]}
    for c in classes:
        tc = train_seq[train_cls == c]
        ref[f"emb_c{c}"], ref[f"k6_c{c}"] = clf(tc)[1], ob.kmer_dist(tc, 6)

    gen = torch.Generator().manual_seed(args.seed)                # the same seeds as sweep_steering.py
    x0 = fm.prior(N, L, gen)
    noise = torch.Generator(device="cpu").manual_seed(args.seed + 99)

    def run_arm(name, steer_fn):
        f = os.path.join(args.out, "arms", name + ".npy")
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

    def evaluate(seq, c):
        lp, emb = clf(seq)
        per = {"target_prob": np.exp(lp[:, c]), "target_acc": (lp.argmax(1) == c).astype(np.float64),
               "target_logp_gain": lp[:, c] - base_lp[:, c], "hamming": ob.hamming(seq, base),
               "gc_drift": np.abs(ob.gc_hard(seq) - base_gc)}
        pooled = {"fbd_target": ob.frechet(emb, ref[f"emb_c{c}"]), "jsd6_target": ob.jsd(ob.kmer_dist(seq, 6), ref[f"k6_c{c}"]),
                  "fbd_all": ob.frechet(emb, ref["emb_test"]), "jsd6": ob.jsd(ob.kmer_dist(seq, 6), ref["k6_val"])}
        return per, pooled

    def logp_for(c):
        def logp(x, alpha):
            p = F.softmax(fm.logits(x, alpha, None), -1)          # clean estimate, gradient through the generator
            if args.form == "mean":
                return F.log_softmax(clf.net(p, t=None), -1)[:, c]
            tot = 0.0
            for _ in range(args.draws):
                u = torch.rand(p.shape[:2], generator=noise).to(p.device)
                idx = (p.detach().cumsum(-1) < u[..., None]).sum(-1).clamp_max(dfm.K - 1)
                hard = F.one_hot(idx, dfm.K).to(p.dtype)
                tot = tot + F.log_softmax(clf.net(hard + p - p.detach(), t=None), -1)[:, c]
            return tot / args.draws
        return logp

    arms = [("window", k, args.width, dfm.window_steps(T, k, args.width)) for k in args.k_fracs]
    arms.append(("all", None, 1.0, frozenset(range(T))))
    pooled_keys = ("fbd_target", "jsd6_target", "fbd_all", "jsd6")
    goal = f"class by classifier gradient ({args.form})"
    per_class_rows, acc = [], {}
    for c in classes:
        per, pooled = evaluate(base, c)
        acc.setdefault(("none", None, 0.0, 0.0), []).append((per, pooled))
        per_class_rows.append(C.sweep_row(f"class{c}", "none", None, 0.0, 0.0, per, **pooled))
        for arm, k, w, steps in arms:
            for s in args.strengths:
                name = f"clsgrad_{args.form}{c}_{'all' if arm == 'all' else f'w{round(k * 100):02d}'}_s{s:g}"
                seq = run_arm(name, lambda sl, steps=steps, s=s: dfm.Steer("grad", steps, s, None, logp_for(c), True))
                per, pooled = evaluate(seq, c)
                acc.setdefault((arm, k, w, s), []).append((per, pooled))
                per_class_rows.append(C.sweep_row(f"class{c}", arm, k, w, s, per, **pooled))
                r = per_class_rows[-1]
                print(f"{name:34s} p(target) {r['target_prob']:.3f}  log-prob gain {r['target_logp_gain']:+.2f}  "
                      f"hamming {r['hamming']:.3f}  fbd_target {r['fbd_target']:.1f}", flush=True)
    rows = []
    for (arm, k, w, s), items in acc.items():
        per = {m: np.concatenate([p[m] for p, _ in items]) for m in items[0][0]}
        pooled = {m: float(np.mean([q[m] for _, q in items])) for m in pooled_keys}
        rows.append(C.sweep_row(goal, arm, k, w, s, per, **pooled))
    goals = {goal: {"target": "target_logp_gain", "target_label": "gain in log-probability of the target class",
                    "higher_is_better": True, "feature": "class_logp", "scale": "mid", "classes": classes,
                    "drift": ["hamming", "gc_drift"], "validity": ["fbd_target", "jsd6_target", "fbd_all", "jsd6"],
                    "also": ["target_prob", "target_acc"],
                    "mechanism": "log q(c | clean estimate) through the clean classifier, form '%s'; conversion "
                                 "p' = p + strength * x (s - <x, s>) (the flat variant of the GC goal), projected onto "
                                 "the simplex; unconditional model outside and inside the window" % args.form}}
    meta = assets.describe(fm, data)
    meta.update({"n_seeds": N, "seed": args.seed, "form": args.form, "draws": args.draws, "width_frac": args.width,
                 "strengths": args.strengths, "simplex_projections": fm.projections, "seconds": round(time.time() - t_start, 1)})
    payload = C.sweep_payload("Enhancer DNA", "Dirichlet FM (Stark et al. 2024), released Fly Brain weights", T, goals, rows, meta)
    payload["per_class"] = {"rows": per_class_rows}
    name = f"sweep_classgrad_{args.form}"
    C.save_json(os.path.join(results, name + ".json"), payload)
    C.plot_sweep(payload, os.path.join(results, name + ".png"))
    print(f"\n{goal}: gain in log-probability of the target class (rows = window start, columns = strength {args.strengths})")
    for arm, k, w, steps in arms:
        vals = [next(r for r in rows if r["arm"] == arm and r["k_frac"] == k and r["scale"] == s)["target_logp_gain"]
                for s in args.strengths]
        print(f"  {'all' if arm == 'all' else '%.1f' % k:4s} " + " ".join(f"{v:+7.2f}" for v in vals))
    print(f"done in {time.time() - t_start:.0f} s -> {results}/{name}.json", flush=True)


if __name__ == "__main__":
    main()
