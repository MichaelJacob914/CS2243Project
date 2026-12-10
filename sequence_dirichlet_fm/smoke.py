"""Small checks that need the released weights but not the Fly Brain data. CPU is enough.

  1. formulas: our torch c_factor and the closed-form guided probabilities against upstream's code;
  2. sampler: the same seeds through the torch and the upstream numpy c_factor give the same sequences;
  3. a stand-in data file in upstream's pickle format (random sequences), so that measure_windows.py and
     sweep_steering.py can be run end to end before the real data is on disk (--make-fake <path>).

Run:  python -I sequence_dirichlet_fm/smoke.py --repo <clone> --workdir <workdir> [--make-fake <pkl>]
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(1, os.path.dirname(HERE))

import numpy as np
import torch

import assets
import dfm
import observables as ob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--make-fake", default=None)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    if args.make_fake:
        rng = np.random.default_rng(0)
        d = {}
        for split, n in (("train", 3000), ("valid", 600), ("test", 600)):
            seq = rng.integers(0, 4, size=(n, 500))
            cls = rng.integers(0, 81, size=n)
            cls[:81] = np.arange(81)
            cls[81:400] = np.repeat(np.array(dfm.TARGET_CLASSES), 80)[:319]      # enough members of the target classes
            d[f"{split}_data"] = np.eye(4, dtype=np.float32)[seq]
            d[f"y_{split}"] = np.eye(81, dtype=np.float32)[cls]
        os.makedirs(os.path.dirname(os.path.abspath(args.make_fake)), exist_ok=True)
        with open(args.make_fake, "wb") as f:
            pickle.dump(d, f)
        print("stand-in data written:", args.make_fake, flush=True)

    g = os.path.join(args.workdir, assets.GEN_DIR, assets.GEN_CKPT)
    c = os.path.join(args.workdir, assets.CLS_DIR)
    fm = dfm.DirichletFM(args.repo, g, None, num_cls=81, device="cpu")
    clf = ob.CleanClassifier(args.repo, os.path.join(c, assets.CLS_CKPT), os.path.join(c, assets.HPARAMS), device="cpu")
    print("formulas:", dfm.selftest_formulas(fm), flush=True)

    x0 = fm.prior(args.n, 500, torch.Generator().manual_seed(0))
    t0 = time.time()
    seq_t, _ = fm.sample(x0)
    dt = time.time() - t0
    fm.cfactor_mode = "numpy"
    seq_n, _ = fm.sample(x0)
    fm.cfactor_mode = "torch"
    print(f"sampler: torch vs upstream numpy c_factor, share of equal bases {(seq_t == seq_n).float().mean():.5f}; "
          f"{dt / fm.n_steps:.3f} s per step for {args.n} sequences on {torch.get_num_threads()} threads", flush=True)
    lp, emb = clf(seq_t.numpy())
    print(f"unconditional: GC {ob.gc_hard(seq_t.numpy()).mean():.3f}, predicted classes {sorted(set(lp.argmax(1).tolist()))}, "
          f"max class prob {np.exp(lp).max(1).mean():.3f}, embedding {emb.shape}", flush=True)
    a, b = np.random.default_rng(0).normal(size=(300, 16)), np.random.default_rng(1).normal(size=(300, 16)) + 0.3
    print("frechet ours / upstream:", ob.frechet(a, b), float(fm.fu.get_wasserstein_dist(a, b)), flush=True)
    print("nan c_factor entries", fm.nan_cfactor, "simplex projections", fm.projections, flush=True)


if __name__ == "__main__":
    main()
