"""Stage 1 for Dirichlet FM on Fly Brain enhancers: when is each feature of a sequence decided? No steering.

Model: the released class-conditional generator run with its "no class" token (unconditional), 99 Euler steps
on alpha = linspace(1, 8, 100). Step fraction = k / 99, 0 = pure noise.

Features (all of the FINISHED sequence unless said otherwise):
  gc           GC fraction                                                       global
  class_logp   clean-classifier log-probabilities of the paper's 4 target classes  composite (vector of 4)
  motif        best window score of a 6-base motif (log-odds matrix from the 6-mer most enriched in class 35
               of the training split, either strand)                             local
  sequence     the sequence itself, one-hot over all 500 positions                 finest (vector of 2000)
  pred_class   the clean classifier's predicted class, one-hot                     composite, categorical
  logp_class<c>, motif_class<c>   the single classes, for the join with stage 2

Measurements (xdomain/common.py):
  open fraction, plan form ("features")        finished sequences re-noised to step k with the model's
        conditional path Dirichlet(1 + (alpha_k - 1) onehot) and regenerated M times.
  open fraction, running chain ("features_chain")   ordinary chains from pure noise; at step k a clean sequence
        is drawn from the chain's own predicted probabilities, re-noised to step k and finished, C times.
  chain agreement    r squared between the feature of the clean estimate at step k (GC and motif on the
        probabilities, classifier on their argmax) and the finished sequence, over ordinary runs.
  null   independent positions with the training split's per-position base frequencies. Its clean points are
        exact draws; everything else runs through the same sampler with the network replaced by the exact
        posterior p(b | x_i) ~ freq_i(b) x_ib^(alpha - 1).

Run:  python -I sequence_dirichlet_fm/measure_windows.py --repo <clone> --workdir <workdir> --data <pkl> --out <dir>
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)                          # -I drops the script directory from sys.path
sys.path.insert(1, os.path.dirname(HERE))         # repository root, for xdomain

import numpy as np
import torch
import torch.nn.functional as F

import assets
import dfm
import observables as ob
from xdomain import common as C

SCALES = {"gc": "coarse", "class_logp": "mid", "motif": "fine", "sequence": "fine", "pred_class": "mid"}
LABELS = {"gc": "GC fraction (global)", "class_logp": "class log-prob. (composite)",
          "motif": "6-base motif (local)", "sequence": "all positions",
          "pred_class": "predicted class"}


class Features:
    def __init__(self, clf, motifs: dict):
        self.clf = clf
        self.pwm = {c: ob.pwm_from_kmer(m["index"]) for c, m in motifs.items()}
        self.main = dfm.TARGET_CLASSES[0]

    def hard(self, seq) -> dict:
        """Features of finished sequences (N, L) -> {name: (N,) or (N, d)} float64."""
        seq = np.asarray(seq)
        lp, _ = self.clf(seq)
        oh = F.one_hot(torch.as_tensor(seq).long(), 4).float()
        out = {"gc": ob.gc_hard(seq), "class_logp": lp[:, list(dfm.TARGET_CLASSES)],
               "motif": ob.motif_score(oh, self.pwm[self.main]).numpy(),
               "sequence": oh.reshape(len(seq), -1).numpy(),
               "pred_class": np.eye(lp.shape[1], dtype=np.float32)[lp.argmax(1)]}
        for c in dfm.TARGET_CLASSES:
            out[f"logp_class{c}"] = lp[:, c]
            out[f"motif_class{c}"] = ob.motif_score(oh, self.pwm[c]).numpy()
        return {k: np.asarray(v, dtype=np.float64) for k, v in out.items()}

    def soft(self, probs: torch.Tensor) -> dict:
        """Features of clean estimates (N, S, L, 4) -> {name: (N, S)}; classifier on the argmax."""
        n, s = probs.shape[:2]
        am = probs.argmax(-1)
        lp, _ = self.clf(am.reshape(n * s, -1))
        lp = lp.reshape(n, s, -1)
        out = {"gc": ob.gc_soft(probs).numpy(), "motif": ob.motif_score(probs, self.pwm[self.main]).numpy(),
               "_argmax": am.numpy().astype(np.uint8), "_pred": lp.argmax(-1)}
        for i, c in enumerate(dfm.TARGET_CLASSES):
            out[f"logp_class{c}"] = lp[:, :, c]
            out[f"motif_class{c}"] = ob.motif_score(probs, self.pwm[c]).numpy()
        return out


def run_chains(fm, n, length, gen, batch, feats: Features | None, keep_steps, keep_n):
    """n ordinary runs from pure noise. Returns finals (n, L), soft features per step {name: (n, 99)} (None when
    feats is None) and the clean estimates of the first keep_n runs at keep_steps (keep_n, len(keep_steps), L, 4)."""
    finals, soft, kept = [], {}, []
    done = 0
    while done < n:
        b = min(batch, n - done)
        seq, probs = fm.sample(fm.prior(b, length, gen), record=True)
        finals.append(seq.cpu().numpy().astype(np.uint8))
        if feats is not None:
            for k, v in feats.soft(probs).items():
                soft.setdefault(k, []).append(v)
        if done < keep_n:
            kept.append(probs[:max(0, keep_n - done), keep_steps].clone())
        done += b
    soft = {k: np.concatenate(v) for k, v in soft.items()} if feats is not None else None
    return np.concatenate(finals), soft, (torch.cat(kept) if kept else None)


def open_curves(fm, feats: Features, steps, fresh: dict, make_start, n_base, n_regen, batch, tag):
    """For every step k: regenerate from make_start(k) -> states (n_base * n_regen, L, 4) at step k, compute the
    features of the finished sequences and the open fraction against `fresh`. Returns {name: {open, lo, hi}}."""
    out = {name: {"open": [], "lo": [], "hi": []} for name in fresh}
    for k in steps:
        t0 = time.time()
        x = make_start(k)
        seq, _ = fm.sample_batched(x, batch, start=k)
        f = feats.hard(seq.numpy())
        for name in fresh:
            v = f[name]
            v = v.reshape(n_base, n_regen, *v.shape[1:])
            o, lo, hi = C.open_fraction(v, fresh[name])
            for key, val in (("open", o), ("lo", lo), ("hi", hi)):
                out[name][key].append(val)
        print(f"[{tag}] step {k:3d}  open gc {out['gc']['open'][-1]:.3f}  class {out['class_logp']['open'][-1]:.3f}"
              f"  motif {out['motif']['open'][-1]:.3f}  sequence {out['sequence']['open'][-1]:.3f}"
              f"  ({time.time() - t0:.1f} s)", flush=True)
    return out


def main():
    ap = assets.add_args(argparse.ArgumentParser())
    ap.add_argument("--n-chain", type=int, default=1000, help="ordinary runs for the chain agreement and the fresh spread")
    ap.add_argument("--n-base", type=int, default=128, help="P: finished samples (plan form) / running chains (chain form)")
    ap.add_argument("--n-regen", type=int, default=16, help="M: regenerations per base sample and step")
    ap.add_argument("--step-stride", type=int, default=5)
    ap.add_argument("--no-null", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    results = args.results or args.out
    os.makedirs(results, exist_ok=True)
    t_start = time.time()

    fm, clf, data = assets.load(args)
    train_seq, train_cls = data["train"]
    L = train_seq.shape[1]
    T = fm.n_steps
    steps = sorted(set(range(0, T, args.step_stride)) | {T - 1})
    step_frac = [k / T for k in steps]
    P, M = args.n_base, args.n_regen
    print(f"device {args.device}, {T} Euler steps, grid steps {steps}", flush=True)

    mpath = os.path.join(args.out, "motifs.json")
    if os.path.exists(mpath):
        motifs = {int(k): v for k, v in json.load(open(mpath)).items()}
    else:
        motifs = {c: ob.enriched_kmer(train_seq, train_cls, c) for c in dfm.TARGET_CLASSES}
        C.save_json(mpath, motifs)
    print("motifs:", {c: (m["kmer"], round(m["presence_in_class"], 3), round(m["presence_elsewhere"], 3)) for c, m in motifs.items()}, flush=True)
    feats = Features(clf, motifs)
    names = ["gc", "class_logp", "motif", "sequence", "pred_class"] + \
            [f"logp_class{c}" for c in dfm.TARGET_CLASSES] + [f"motif_class{c}" for c in dfm.TARGET_CLASSES]

    def measure(tag, base_clean, seed):
        """Chains + both open-fraction forms for the current predictor of `fm` (network or null).
        base_clean: finished sequences for the plan form, or None to use the chains' own finals."""
        gen = torch.Generator().manual_seed(seed)
        finals, soft, kept = run_chains(fm, args.n_chain, L, gen, args.batch, feats, steps, P)
        fresh = feats.hard(finals)
        fresh = {n: fresh[n] for n in names}
        base = finals[:P] if base_clean is None else base_clean[:P]
        base_t = torch.as_tensor(base).long()

        def plan_start(k):
            return fm.renoise(base_t.repeat_interleave(M, 0), k, gen)

        def chain_start(k):
            p = kept[:, steps.index(k)]                                       # (P, L, 4) clean estimate at step k
            draw = torch.multinomial(p.reshape(-1, 4).double().clamp_min(0), M, replacement=True, generator=gen)
            draw = draw.reshape(P, L, M).permute(0, 2, 1).reshape(P * M, L)   # (P * M, L)
            return fm.renoise(draw, k, gen)

        plan = open_curves(fm, feats, steps, fresh, plan_start, P, M, args.batch, f"{tag} plan")
        chain = open_curves(fm, feats, steps, fresh, chain_start, P, M, args.batch, f"{tag} chain")
        # chain agreement: clean estimate at every step against the finished sequence
        final_f = feats.hard(finals)
        agree = {}
        for n in ("gc", "motif") + tuple(f"logp_class{c}" for c in dfm.TARGET_CLASSES) + tuple(f"motif_class{c}" for c in dfm.TARGET_CLASSES):
            agree[n] = C.chain_agreement(soft[n], final_f[n])
        agree["class_logp"] = np.nanmean([agree[f"logp_class{c}"] for c in dfm.TARGET_CLASSES], 0)
        agree["sequence"] = (soft["_argmax"] == finals[:, None, :]).mean((0, 2))            # share of equal positions
        agree["pred_class"] = (soft["_pred"] == final_f["pred_class"].argmax(1)[:, None]).mean(0)
        stats = {"gc_mean": float(fresh["gc"].mean()), "gc_sd": float(fresh["gc"].std()),
                 "fresh_var": {n: float(np.var(fresh[n], axis=0, ddof=1).sum()) for n in names},
                 "target_class_prob_mean": {str(c): float(np.exp(fresh[f"logp_class{c}"]).mean()) for c in dfm.TARGET_CLASSES}}
        np.savez_compressed(os.path.join(args.out, f"stage1_{tag}.npz"), finals=finals, steps=np.array(steps),
                            **{f"plan_{n}": np.array(plan[n]["open"]) for n in names},
                            **{f"chain_{n}": np.array(chain[n]["open"]) for n in names},
                            **{f"agree_{n}": np.asarray(v) for n, v in agree.items()})
        return finals, plan, chain, agree, stats

    fm.use_null(None)
    finals, plan, chain, agree, stats = measure("model", None, args.seed)
    null = None
    if not args.no_null:
        freq = assets.base_frequencies(train_seq)
        g0 = torch.Generator().manual_seed(args.seed + 1000)
        exact = torch.multinomial(freq.double(), P, replacement=True, generator=g0).T.numpy().astype(np.uint8)  # (P, L)
        fm.use_null(freq)
        n_finals, n_plan, n_chain, n_agree, n_stats = measure("null", exact, args.seed + 1)
        fm.use_null(None)
        null = (n_plan, n_chain, n_stats)

    agree_frac = [i / T for i in range(T)]

    def entries(curves, null_curves, with_agreement):
        out = {}
        for n in names:
            base = n.split("_class")[0] if n.startswith(("logp_class", "motif_class")) else n
            scale = {"logp": "mid", "motif": "fine"}.get(base, SCALES.get(n, ""))
            label = LABELS.get(n, n.replace("logp_class", "log-prob. of class ").replace("motif_class", "motif of class "))
            note = ""
            if n == "sequence" and with_agreement:
                note = "agreement = share of positions whose argmax already equals the finished base (not r squared)"
            if n == "pred_class" and with_agreement:
                note = "agreement = share of runs whose predicted class already equals the final one (not r squared)"
            out[n] = C.window_feature(step_frac, curves[n]["open"], curves[n]["lo"], curves[n]["hi"],
                                      open_null=null_curves[n]["open"] if null_curves else None,
                                      agreement=agree[n] if with_agreement else None,
                                      agreement_frac=agree_frac if with_agreement else None,
                                      scale=scale, label=label, fresh_var=stats["fresh_var"][n], note=note)
        return out

    meta = assets.describe(fm, data)
    meta.update({
        "n_chain": args.n_chain, "P": P, "M": M, "seed": args.seed, "steps": steps,
        "alpha_at_step": [fm.alpha(k) for k in steps],
        "unconditional": "the class-conditional generator with its 'no class' token at every step",
        "motifs": motifs,
        "motif_definition": "6-mer (either strand) with the highest log2 presence ratio class vs rest in the training "
                            "split among 6-mers present in >= 15 % of the class; log-odds matrix with 0.85 on the "
                            "consensus base; score = best window on either strand",
        "plan_form": "finished sequence -> x_k ~ Dirichlet(1 + (alpha_k - 1) onehot), Euler steps k..98, M times; "
                     "O = mean_i Var_j f_ij / Var_fresh f (xdomain.common.open_fraction)",
        "chain_form": "ordinary chain from noise; at step k a clean sequence is drawn position-wise from the chain's "
                      "predicted probabilities, re-noised to step k as above and finished, M times per chain",
        "null": None if null is None else {
            "definition": "independent positions; per-position base frequencies of the training split (+1 pseudo-count); "
                          "predictor p(b | x_i) ~ freq_i(b) x_ib^(alpha - 1) in place of the network, same sampler, "
                          "same re-noising; plan-form clean points are exact draws from the frequencies; "
                          "fresh spread from the null sampler started at pure noise",
            "stats": null[2]},
        "model_stats": stats, "data_gc_mean": float(ob.gc_hard(train_seq).mean()), "data_gc_sd": float(ob.gc_hard(train_seq).std()),
        "nan_cfactor": fm.nan_cfactor, "simplex_projections": fm.projections,
        "seconds": round(time.time() - t_start, 1),
    })
    payload = C.windows_payload("Enhancer DNA", "Dirichlet FM (Stark et al. 2024), released Fly Brain weights",
                                T, step_frac, entries(plan, null[0] if null else None, True), meta)
    payload["features_chain"] = entries(chain, null[1] if null else None, False)
    C.save_json(os.path.join(results, "windows.json"), payload)
    C.plot_windows(payload, os.path.join(results, "windows.png"))
    chain_payload = dict(payload, features=payload["features_chain"],
                         domain="Enhancer DNA, running chain")
    C.plot_windows(chain_payload, os.path.join(results, "windows_chain.png"))
    for form, key in (("plan", "features"), ("chain", "features_chain")):
        print(form, {n: (None if f["midpoint"] != f["midpoint"] else round(f["midpoint"], 3),
                         round(f.get("midpoint_null", float("nan")), 3)) for n, f in payload[key].items()}, flush=True)
    print(f"done in {time.time() - t_start:.0f} s -> {results}/windows.json", flush=True)


if __name__ == "__main__":
    main()
