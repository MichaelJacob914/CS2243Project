"""Observables for Fly Brain enhancer sequences (500 bases, A C G T = 0 1 2 3). Pure sequence statistics plus the
frozen classifier that ships with Dirichlet Flow Matching (the "clean" one, trained on clean sequences and used by
the paper for evaluation and for the Frechet distance, FBD)."""
from __future__ import annotations

import pickle

import numpy as np
import torch
import torch.nn.functional as F

K = 4
COMP = np.array([3, 2, 1, 0])           # complement of A C G T


# ---- data ----
def load_flybrain(pkl_path: str) -> dict:
    """Upstream's EnhancerDataset reads the same pickle: one-hot sequences and one-hot class labels per split.
    Returns {split: (seq uint8 (N, 500), cls int64 (N,))} for train / valid / test."""
    with open(pkl_path, "rb") as f:
        d = pickle.load(f)
    out = {}
    for split in ("train", "valid", "test"):
        out[split] = (np.argmax(d[f"{split}_data"], -1).astype(np.uint8), np.argmax(d[f"y_{split}"], -1).astype(np.int64))
    return out


# ---- simple statistics ----
def gc_soft(p: torch.Tensor) -> torch.Tensor:
    """Expected GC fraction of probabilities (..., L, 4)."""
    return (p[..., 1] + p[..., 2]).mean(-1)


def gc_hard(seq) -> np.ndarray:
    s = np.asarray(seq)
    return ((s == 1) | (s == 2)).mean(-1)


def hamming(a, b) -> np.ndarray:
    return (np.asarray(a) != np.asarray(b)).mean(-1)


def kmer_dist(seqs: np.ndarray, k: int) -> np.ndarray:
    """Pooled k-mer frequencies over all sequences (forward strand), length 4^k."""
    s = np.asarray(seqs).astype(np.int64)
    idx = np.zeros((s.shape[0], s.shape[1] - k + 1), dtype=np.int64)
    for j in range(k):
        idx = idx * 4 + s[:, j:s.shape[1] - k + 1 + j]
    c = np.bincount(idx.ravel(), minlength=4 ** k).astype(np.float64)
    return c / c.sum()


def jsd(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    m = 0.5 * (p + q)

    def kl(a, b):
        nz = a > 0
        return float((a[nz] * np.log2(a[nz] / b[nz])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


# ---- short motif ----
def kmer_presence(seqs: np.ndarray, k: int = 6) -> np.ndarray:
    """Fraction of sequences that contain each k-mer on either strand, length 4^k."""
    s = np.asarray(seqs).astype(np.int64)
    n, L = s.shape
    idx = np.zeros((n, L - k + 1), dtype=np.int64)
    ridx = np.zeros((n, L - k + 1), dtype=np.int64)
    for j in range(k):
        idx = idx * 4 + s[:, j:L - k + 1 + j]
        ridx = ridx + (3 - s[:, j:L - k + 1 + j]) * 4 ** j       # reverse complement of the same window
    pres = np.zeros(4 ** k)
    for a in range(0, n, 4096):
        both = np.concatenate([idx[a:a + 4096], ridx[a:a + 4096]], 1)
        rows = np.repeat(np.arange(both.shape[0]), both.shape[1])
        m = np.zeros((both.shape[0], 4 ** k), dtype=bool)
        m[rows, both.ravel()] = True
        pres += m.sum(0)
    return pres / n


def enriched_kmer(seqs: np.ndarray, cls: np.ndarray, target: int, k: int = 6, min_presence: float = 0.15) -> dict:
    """The k-mer (either strand) whose presence is most enriched in class `target` against all other sequences,
    among k-mers present in at least `min_presence` of the class. Returns the k-mer and its statistics."""
    inc = kmer_presence(seqs[cls == target], k)
    out = kmer_presence(seqs[cls != target], k)
    lo = np.log2((inc + 1e-4) / (out + 1e-4))
    lo[inc < min_presence] = -np.inf
    best = int(np.argmax(lo))
    digits = [(best // 4 ** (k - 1 - j)) % 4 for j in range(k)]
    return {"kmer": "".join("ACGT"[d] for d in digits), "index": digits, "presence_in_class": float(inc[best]),
            "presence_elsewhere": float(out[best]), "log2_enrichment": float(lo[best]), "class": int(target),
            "n_class": int((cls == target).sum())}


def pwm_from_kmer(digits, match: float = 0.85) -> torch.Tensor:
    """Log-odds matrix (k, 4) against a uniform background for a consensus k-mer: the consensus base has
    probability `match`, the three others share the rest."""
    k = len(digits)
    pwm = torch.full((k, K), (1.0 - match) / 3.0)
    pwm[torch.arange(k), torch.tensor(digits)] = match
    return torch.log(pwm / 0.25)


def motif_score(p: torch.Tensor, logodds: torch.Tensor) -> torch.Tensor:
    """Best window score of the motif on either strand. p: (..., L, 4) probabilities or one-hot sequences.
    score(i) = sum_j sum_b p[i + j, b] W[j, b]; the reverse strand uses the reverse-complemented matrix."""
    shape = p.shape[:-2]
    x = p.reshape(-1, p.shape[-2], K).transpose(1, 2).float()                       # (N, 4, L)
    w_f = logodds.to(x).T.unsqueeze(0)                                              # (1, 4, k)
    w_r = torch.flip(logodds.to(x), dims=(0, 1)).T.unsqueeze(0)                     # reverse complement
    s = torch.maximum(F.conv1d(x, w_f).amax(-1), F.conv1d(x, w_r).amax(-1)).squeeze(1)
    return s.reshape(shape)


# ---- frozen classifier ----
class CleanClassifier:
    """The paper's evaluation classifier (clean sequences in, 81 Fly Brain classes out)."""

    def __init__(self, repo: str, ckpt: str, hparams: str, num_cls: int = 81, device: str = "cpu"):
        from dfm import load_network
        self.device = torch.device(device)
        self.net, self.args = load_network(repo, ckpt, hparams, num_cls, classifier=True, device=self.device)
        assert self.args.clean_data, "expected the classifier trained on clean sequences"

    @torch.no_grad()
    def __call__(self, seq, batch: int = 1024):
        """seq (N, L) integer bases. Returns (log-probabilities (N, 81), embeddings (N, hidden)), numpy float32.
        The embedding is the first layer of the classification head, upstream's choice for the Frechet distance."""
        seq = torch.as_tensor(np.asarray(seq)).long()
        lp, emb = [], []
        for a in range(0, seq.shape[0], batch):
            logits, e = self.net(seq[a:a + batch].to(self.device), t=None, return_embedding=True)
            lp.append(F.log_softmax(logits, -1).cpu())
            emb.append(e.cpu())
        return torch.cat(lp).numpy(), torch.cat(emb).numpy()


def frechet(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    """Frechet distance between Gaussian fits of two embedding sets; same formula as upstream's
    utils.flow_utils.get_wasserstein_dist (checked against it in the smoke test)."""
    from scipy.linalg import sqrtm
    if len(emb_a) < 2 or len(emb_b) < 2:
        return float("nan")
    mu1, s1 = emb_a.mean(0), np.cov(emb_a, rowvar=False)
    mu2, s2 = emb_b.mean(0), np.cov(emb_b, rowvar=False)
    covmean = sqrtm(s1.dot(s2))
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(np.sum((mu1 - mu2) ** 2) + np.trace(s1 + s2 - 2.0 * covmean))
