"""Where the released Dirichlet FM files live, and one loader used by every script in this directory.

Checkpoints (names from the upstream README, files from workdir.zip):
  generator   DNA_valOnTrain_epoch12Eval_uncondFID_FIDearlyS_probAddGuidance3_2024-01-07_16-23-01/epoch=1329-step=436240.ckpt
              the class-conditional Fly Brain model trained with class dropout (30 % "no class"), the one behind
              the paper's classifier-free guidance rows. Its "no class" branch is our unconditional model.
  classifier  clsDNAclean_cnn_1stack_2023-12-30_15-01-30/epoch=15-step=10480.ckpt
              trained on clean sequences; the paper's evaluation classifier (target-class probability, FBD).
"""
from __future__ import annotations

import os

import numpy as np
import torch

GEN_DIR = "DNA_valOnTrain_epoch12Eval_uncondFID_FIDearlyS_probAddGuidance3_2024-01-07_16-23-01"
GEN_CKPT = "epoch=1329-step=436240.ckpt"
CLS_DIR = "clsDNAclean_cnn_1stack_2023-12-30_15-01-30"
CLS_CKPT = "epoch=15-step=10480.ckpt"
HPARAMS = os.path.join("lightning_logs", "version_0", "hparams.yaml")


def add_args(ap):
    ap.add_argument("--repo", required=True, help="clone of HannesStark/dirichlet-flow-matching")
    ap.add_argument("--workdir", required=True, help="unpacked workdir.zip (folder that contains DNA_* and cls*)")
    ap.add_argument("--data", required=True, help="DeepFlyBrain_data.pkl")
    ap.add_argument("--out", required=True, help="directory for raw arrays and per-arm files")
    ap.add_argument("--results", default=None, help="directory for the small json / png summaries")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--cfactor", default="torch", choices=["torch", "numpy"])
    ap.add_argument("--gen-dir", default=GEN_DIR)
    ap.add_argument("--gen-ckpt", default=GEN_CKPT)
    return ap


def load(args):
    """Returns (fm, clf, data): the generator wrapper, the clean classifier, {split: (seq, cls)}."""
    import dfm
    import observables as ob

    data = ob.load_flybrain(args.data)
    num_cls = int(max(c.max() for _, c in data.values())) + 1
    g = os.path.join(args.workdir, args.gen_dir)
    c = os.path.join(args.workdir, CLS_DIR)
    hp = os.path.join(g, HPARAMS)
    fm = dfm.DirichletFM(args.repo, os.path.join(g, args.gen_ckpt), hp if os.path.exists(hp) else None, num_cls=num_cls,
                         device=args.device, cfactor=args.cfactor)
    clf = ob.CleanClassifier(args.repo, os.path.join(c, CLS_CKPT), os.path.join(c, HPARAMS), num_cls=num_cls,
                             device=args.device)
    return fm, clf, data


def describe(fm, data) -> dict:
    a = fm.args
    return {"upstream_commit": "6f36061", "generator": f"{GEN_DIR}/{GEN_CKPT}",
            "classifier": f"{CLS_DIR}/{CLS_CKPT}", "class_conditional": fm.conditional,
            "cls_free_noclass_ratio": getattr(a, "cls_free_noclass_ratio", None),
            "alpha_max": fm.alpha_max, "alpha_scale_training": getattr(a, "alpha_scale", None),
            "n_euler_steps": fm.n_steps, "grid": "linspace(1, alpha_max, 100)", "num_cnn_stacks": a.num_cnn_stacks,
            "hidden_dim": a.hidden_dim, "prior_pseudocount": fm.pp, "flow_temp": fm.flow_temp,
            "splits": {k: int(len(v[0])) for k, v in data.items()},
            "num_classes": int(max(c.max() for _, c in data.values())) + 1,
            "final_sequence": "argmax of the logits of the last Euler step (upstream's rule)"}


def base_frequencies(train_seq: np.ndarray) -> torch.Tensor:
    """Per-position base frequencies of the training split, (L, 4), with one pseudo-count per base."""
    L = train_seq.shape[1]
    f = np.stack([(train_seq == b).sum(0) for b in range(4)], 1).astype(np.float64) + 1.0
    return torch.from_numpy(f / f.sum(1, keepdims=True)).float().reshape(L, 4)
