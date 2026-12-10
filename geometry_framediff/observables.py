"""Pure 3D geometry of CA traces. numpy functions take (..., L, 3) arrays in Angstrom and return (...,) arrays;
the two torch functions are the differentiable ones used for guidance."""
from __future__ import annotations

import numpy as np
import torch

CA_CA, CLASH, HELIX_D0, HELIX_SIGMA = 3.8, 3.0, 6.2, 1.0


def rg(ca: np.ndarray) -> np.ndarray:
    c = ca - ca.mean(-2, keepdims=True)
    return np.sqrt((c * c).sum(-1).mean(-1))


def helix_proxy(ca: np.ndarray) -> np.ndarray:
    """Spec formula: mean over i of exp(-(|p_{i+4} - p_i| - 6.2)^2 / (2 sigma^2)), sigma = 1 A."""
    d = np.linalg.norm(ca[..., 4:, :] - ca[..., :-4, :], axis=-1)
    return np.exp(-((d - HELIX_D0) ** 2) / (2 * HELIX_SIGMA ** 2)).mean(-1)


def ca_mae(ca: np.ndarray) -> np.ndarray:
    """Mean | |p_{i+1} - p_i| - 3.8 | over consecutive residues."""
    return np.abs(np.linalg.norm(ca[..., 1:, :] - ca[..., :-1, :], axis=-1) - CA_CA).mean(-1)


def clash_rate(ca: np.ndarray) -> np.ndarray:
    """Fraction of residue pairs with |i - j| >= 2 closer than 3.0 A."""
    L = ca.shape[-2]
    d = np.linalg.norm(ca[..., :, None, :] - ca[..., None, :, :], axis=-1)
    iu = np.triu_indices(L, k=2)
    return (d[..., iu[0], iu[1]] < CLASH).mean(-1)


def sse_fractions(ca: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Helix and strand fraction per trace from biotite's P-SEA annotation of the CA trace. ca: (N, L, 3)."""
    import biotite.structure as struc
    ca = np.asarray(ca, dtype=np.float32).reshape(-1, ca.shape[-2], 3)
    L = ca.shape[1]
    helix, strand = np.full(len(ca), np.nan), np.full(len(ca), np.nan)
    for n in range(len(ca)):
        if not np.isfinite(ca[n]).all() or np.abs(ca[n]).max() > 1e4:
            continue
        arr = struc.AtomArray(L)
        arr.coord = ca[n]
        arr.atom_name[:], arr.res_name[:], arr.chain_id[:], arr.element[:] = "CA", "GLY", "A", "C"
        arr.res_id = np.arange(1, L + 1)
        try:
            sse = struc.annotate_sse(arr)
        except Exception:
            continue
        helix[n], strand[n] = float((sse == "a").mean()), float((sse == "b").mean())
    return helix, strand


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """RMSD after optimal superposition, residue i matched to residue i. a, b: (N, L, 3)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    out = np.full(len(a), np.nan)
    ok = np.isfinite(a).all((-1, -2)) & np.isfinite(b).all((-1, -2)) & (np.abs(a).max((-1, -2)) < 1e6)
    if not ok.any():
        return out
    a = a[ok] - a[ok].mean(-2, keepdims=True)
    b = b[ok] - b[ok].mean(-2, keepdims=True)
    h = np.einsum("nia,nib->nab", a, b)
    u, s, vt = np.linalg.svd(h)
    sign = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    s[:, -1] *= sign
    e0 = (a * a).sum((-1, -2)) + (b * b).sum((-1, -2))
    out[ok] = np.sqrt(np.clip(e0 - 2 * s.sum(-1), 0, None) / a.shape[-2])
    return out


def tm_score(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """TM-score from tmtools' TM-align (normalised by the common length). a, b: (N, L, 3)."""
    import tmtools
    seq = "A" * a.shape[-2]
    out = np.full(len(a), np.nan)
    for n in range(len(a)):
        if np.isfinite(a[n]).all() and np.isfinite(b[n]).all() and np.abs(a[n]).max() < 1e4:
            try:
                out[n] = tmtools.tm_align(a[n].astype(np.float64), b[n].astype(np.float64), seq, seq).tm_norm_chain1
            except Exception:
                pass
    return out


def basic(ca: np.ndarray) -> dict:
    """The cheap features, any leading shape."""
    return {"rg": rg(ca), "helix_proxy": helix_proxy(ca), "ca_mae": ca_mae(ca), "clash_rate": clash_rate(ca)}


def full(ca: np.ndarray) -> dict:
    """All features of (N, L, 3) traces."""
    f = basic(ca)
    f["helix_frac"], f["strand_frac"] = sse_fractions(ca)
    return f


# ---- differentiable (guidance) ----
def rg_t(ca: torch.Tensor) -> torch.Tensor:
    c = ca - ca.mean(-2, keepdim=True)
    return torch.sqrt((c * c).sum(-1).mean(-1) + 1e-8)


def helix_proxy_t(ca: torch.Tensor) -> torch.Tensor:
    d = torch.sqrt(((ca[..., 4:, :] - ca[..., :-4, :]) ** 2).sum(-1) + 1e-8)
    return torch.exp(-((d - HELIX_D0) ** 2) / (2 * HELIX_SIGMA ** 2)).mean(-1)
