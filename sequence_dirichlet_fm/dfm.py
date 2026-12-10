"""Thin wrapper around Dirichlet Flow Matching (HannesStark/dirichlet-flow-matching @ 6f36061), Fly Brain enhancers.

Upstream supplies the networks (model/dna_models.py: CNNModel), the released weights and the flow utilities
(utils/flow_utils.py). The sampler here is ours, written to follow upstream's `DNAModule.dirichlet_flow_inference`
(lightning_modules/dna_module.py) step for step, with three additions that upstream does not expose:
  * the predicted clean probabilities of every step are returned;
  * sampling can start from a finished sequence re-noised to step k with the model's own conditional path;
  * a guidance term acts only on a chosen set of steps.

Facts read from the upstream code (not from the paper):
  * time is the Dirichlet concentration alpha, from 1 (uniform noise on the simplex) to alpha_max = 8;
    `--num_integration_steps 100` means the grid linspace(1, 8, 100), i.e. 99 Euler steps;
  * conditional path of a clean base b: x ~ Dirichlet(1 + (alpha - 1) e_b), independently per position;
  * the network sees the "expanded simplex" (x scaled by a time-dependent prior weight, twice) and returns logits
    of the clean base per position; the flow is sum_b p(b | x) c(x_b, alpha) (e_b - x);
  * the finished sequence is the argmax of the LAST step's logits (the state x after the last update is unused).
    With classifier-free guidance on, those are the class-conditional logits; classifier guidance does not
    change the returned logits at all;
  * classifier-free guidance in every released Fly Brain command is "probability addition":
    p = g p_cond + (1 - g) p_uncond, projected back onto the simplex when an entry is negative;
  * classifier guidance adds the classifier's gradient to the model's score and converts the sum back to
    probabilities with a 4x4 solve per position. In closed form that is
        p' = p + x * (s - <x, s>) / (alpha - 1),      s = centred gradient of log p(y | x),
    so the same gradient moves the probabilities by 1 / (alpha - 1): very strongly at the first steps
    (upstream uses alpha - 1 = 1e-4 at step 0) and weakly near the end. Upstream also averages the classifier
    loss over the batch, so its gradient is 1 / batch_size of the per-sequence gradient.

Order of the alphabet: A, C, G, T = 0, 1, 2, 3 (upstream's printing code).
"""
from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

K = 4
TARGET_CLASSES = (35, 2, 68, 16)        # the classes of the paper's class-conditional experiments (upstream README)
_ARG_DEFAULTS = dict(clean_data=False, cls_expanded_simplex=False, cls_free_guidance=False, dropout=0.0,
                     mode="dirichlet", num_cnn_stacks=1, hidden_dim=128, prior_pseudocount=2, alpha_max=8,
                     flow_temp=1.0)


def _import_upstream(repo: str):
    repo = str(Path(repo).resolve())
    if repo not in sys.path:
        sys.path.insert(0, repo)
    from model.dna_models import CNNModel                      # upstream network
    from utils import flow_utils                               # upstream flow utilities
    return CNNModel, flow_utils


def load_hparams(path: str):
    """Upstream's hparams.yaml holds an argparse.Namespace under 'args' (written by Lightning)."""
    import yaml
    with open(path) as f:
        hp = yaml.load(f, Loader=yaml.UnsafeLoader)             # same loader as upstream's load_classifiers
    args = hp["args"] if isinstance(hp, dict) else hp.args
    for k, v in _ARG_DEFAULTS.items():
        if not hasattr(args, k):
            setattr(args, k, v)
    return args, hp


def load_network(repo: str, ckpt: str, hparams: str | None, num_cls: int, classifier: bool, device):
    """Build upstream's CNNModel and load the released weights (a Lightning checkpoint). The arguments the network
    was built with come from hparams.yaml when the release has one (the classifiers), otherwise from the
    checkpoint's own 'hyper_parameters' (the Fly Brain generators ship without a yaml)."""
    CNNModel, _ = _import_upstream(repo)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    if hparams is not None:
        args, _hp = load_hparams(hparams)
    else:
        args = ck["hyper_parameters"]["args"]
        for k, v in _ARG_DEFAULTS.items():
            if not hasattr(args, k):
                setattr(args, k, v)
    net = CNNModel(args, alphabet_size=K, num_cls=num_cls, classifier=classifier)
    sd = {k[len("model."):]: v for k, v in ck["state_dict"].items()
          if k.startswith("model.") and "cls_model" not in k and "distill_model" not in k}
    net.load_state_dict(sd)                                     # strict: every key must match
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, args


@dataclass
class Steer:
    """What acts at which steps. kind: 'none', 'cfg' (classifier-free, probability addition), 'grad' (gradient of
    a log-probability, upstream's classifier-guidance conversion). `steps` are Euler step indices 0..n_steps-1."""
    kind: str = "none"
    steps: frozenset = field(default_factory=frozenset)
    scale: float = 0.0
    cls: torch.Tensor | None = None            # (B,) target class per sample ('cfg', or 'grad' with a classifier)
    logp: object | None = None                 # 'grad': callable (x (B, L, 4) with grad, alpha float) -> (B,)
    flat: bool = False                         # 'grad': drop the 1 / (alpha - 1) factor of the conversion (ours)


class DirichletFM:
    def __init__(self, repo: str, ckpt: str, hparams: str | None = None, num_cls: int = 81, device: str = "cpu",
                 n_grid: int = 100, cfactor: str = "torch"):
        self.device = torch.device(device)
        self.net, self.args = load_network(repo, ckpt, hparams, num_cls, classifier=False, device=self.device)
        _, fu = _import_upstream(repo)
        self.fu = fu
        self.num_cls = num_cls
        self.conditional = bool(self.args.cls_free_guidance)   # trained with a "no class" token (index num_cls)
        self.alpha_max = float(self.args.alpha_max)
        self.pp = float(self.args.prior_pseudocount)
        self.flow_temp = float(getattr(self.args, "flow_temp", 1.0))
        self.condflow = fu.DirichletConditionalFlow(K=K, alpha_spacing=0.001, alpha_max=self.alpha_max)  # as upstream
        self.t_span = torch.linspace(1, self.alpha_max, n_grid, device=self.device)
        self.n_steps = n_grid - 1
        self.cfactor_mode = cfactor
        self._grid_bs = torch.from_numpy(self.condflow.bs).to(self.device)                      # float64, (1000,)
        self._dcdf = torch.from_numpy(self.condflow.beta_cdfs_derivative).to(self.device)       # float64
        self.eye = torch.eye(K, device=self.device)
        self.nan_cfactor = 0
        self.projections = 0
        self.null_logprior = None                # set by use_null(): closed-form predictor instead of the network

    # ---- pieces ----
    def alpha(self, k: int) -> float:
        """Concentration at the input of Euler step k (k = 0: pure noise)."""
        return float(self.t_span[k])

    def nocls(self, n: int) -> torch.Tensor:
        return torch.full((n,), self.num_cls, device=self.device, dtype=torch.long)

    def logits(self, x: torch.Tensor, alpha: float, cls: torch.Tensor | None) -> torch.Tensor:
        """Logits of the clean base at every position. cls None = unconditional (the 'no class' token)."""
        if self.null_logprior is not None:       # structure-free null: exact posterior of independent positions
            return self.null_logprior + (alpha - 1.0) * torch.log(x.clamp_min(1e-30))
        a = torch.full((x.shape[0],), alpha, device=self.device, dtype=x.dtype)
        xe, _ = self.fu.expand_simplex(x, a, self.pp)
        if self.conditional:
            return self.net(xe, t=a, cls=self.nocls(x.shape[0]) if cls is None else cls)
        return self.net(xe, t=a)

    def use_null(self, base_freq: torch.Tensor | None):
        """base_freq (L, 4): per-position base frequencies. The network is replaced by the exact posterior of a
        model with independent positions, p(b | x_i) ~ freq_i(b) x_ib^(alpha - 1). None switches back."""
        self.null_logprior = None if base_freq is None else torch.log(base_freq.to(self.device).float().clamp_min(1e-8))[None]

    def c_factor(self, x: torch.Tensor, alpha: float) -> torch.Tensor:
        if self.cfactor_mode == "numpy":         # upstream, verbatim
            c = torch.from_numpy(self.condflow.c_factor(x.detach().cpu().numpy(), alpha)).to(x)
        else:                                    # same formula in torch (float64), checked against upstream in selftest
            import math
            bs = x.double()
            out1 = math.exp(math.lgamma(alpha) + math.lgamma(K - 1) - math.lgamma(alpha + K - 1))   # Beta(alpha, K-1)
            out2 = torch.where(bs < 1, out1 / (1 - bs) ** (K - 1), torch.zeros_like(bs))
            pw = bs ** (alpha - 1)
            out = torch.where(pw > 0, out2 / pw, torch.zeros_like(bs))
            row = self._dcdf[int(np.argmin(np.abs(alpha - self.condflow.alphas)))]
            pos = (bs.clamp(0, 1) * (row.numel() - 1))
            lo = pos.floor().clamp(0, row.numel() - 2).long()
            w = pos - lo
            interp = -(row[lo] * (1 - w) + row[lo + 1] * w)
            c = (interp * out).to(x.dtype)
        bad = torch.isnan(c)
        if bad.any():                            # upstream: --allow_nan_cfactor (set in the released CFG commands)
            self.nan_cfactor += int(bad.sum())
            c = torch.nan_to_num(c)
        return c

    def _on_simplex(self, p: torch.Tensor) -> torch.Tensor:
        ok = torch.allclose(p.sum(2), torch.ones(p.shape[:2], device=p.device), atol=1e-4) and bool((p >= 0).all())
        if ok:
            return p
        self.projections += 1
        return self.fu.simplex_proj(p)

    def grad_guided_probs(self, x: torch.Tensor, alpha: float, p: torch.Tensor, steer: Steer) -> torch.Tensor:
        """Upstream's classifier-guidance conversion (get_cls_guided_flow with guidance_scale 1), closed form.
        s = scale * centred d logp / dx; p' = p + x (s - <x, s>) / (alpha - 1 + 1e-4).
        steer.flat (not upstream): p' = p + x (s - <x, s>), the same move in probability at every step."""
        with torch.enable_grad():
            xg = x.detach().clone().requires_grad_(True)
            lp = steer.logp(xg, alpha)
            g, = torch.autograd.grad(lp.sum(), xg)
        s = steer.scale * (g - g.mean(-1, keepdim=True))
        s = torch.nan_to_num(s)
        return p + x * (s - (x * s).sum(-1, keepdim=True)) / (1.0 if steer.flat else alpha - 1.0 + 1e-4)

    # ---- sampling ----
    def prior(self, n: int, length: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """Uniform Dirichlet noise, drawn on the CPU from `generator` so that seeds do not depend on the device."""
        e = -torch.log(torch.rand((n, length, K), generator=generator, dtype=torch.float64).clamp_min(1e-300))
        return (e / e.sum(-1, keepdim=True)).float().to(self.device)

    def renoise(self, seq: torch.Tensor, k: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """The model's conditional path at the input of step k: Dirichlet(1 + (alpha_k - 1) onehot(seq))."""
        conc = torch.ones((*seq.shape, K), dtype=torch.float64)
        conc = conc + F.one_hot(seq.cpu(), K).double() * (self.alpha(k) - 1.0)
        g = torch._standard_gamma(conc, generator=generator).clamp_min(1e-300)
        return (g / g.sum(-1, keepdim=True)).float().to(self.device)

    @torch.no_grad()
    def sample(self, x: torch.Tensor, start: int = 0, steer: Steer | None = None, record: bool = False):
        """Euler steps start..n_steps-1 from state x (at alpha(start)). Returns (seq, probs) where seq (B, L) is the
        argmax of the last step's logits and probs (B, n_steps - start, L, 4) the clean estimate of every step
        (None unless record)."""
        steer = steer or Steer()
        B = x.shape[0]
        probs, out_logits = [], None
        for i in range(start, self.n_steps):
            s, t = float(self.t_span[i]), float(self.t_span[i + 1])
            active = i in steer.steps
            if steer.kind == "cfg" and active:
                lc = self.logits(x, s, steer.cls)
                lu = self.logits(x, s, None)
                pc, pu = F.softmax(lc / self.flow_temp, -1), F.softmax(lu / self.flow_temp, -1)
                flow_p = pc * steer.scale + pu * (1.0 - steer.scale)
                out_logits = lc                               # upstream returns the conditional logits
            else:
                out_logits = self.logits(x, s, None)
                flow_p = F.softmax(out_logits / self.flow_temp, -1)
                if steer.kind == "grad" and active:
                    flow_p = self.grad_guided_probs(x, s, flow_p, steer)
            flow_p = self._on_simplex(flow_p)
            c = self.c_factor(x, s)
            cond_flows = (self.eye - x.unsqueeze(-1)) * c.unsqueeze(-2)
            flow = (flow_p.unsqueeze(-2) * cond_flows).sum(-1)
            x = self._on_simplex(x + flow * (t - s))
            if record:
                probs.append(F.softmax(out_logits, -1).cpu())
        return out_logits.argmax(-1), (torch.stack(probs, 1) if record else None)

    def sample_batched(self, x: torch.Tensor, batch: int, start: int = 0, steer_fn=None, record: bool = False):
        """sample() over chunks of `batch`. steer_fn(slice) -> Steer for that chunk (per-sample targets)."""
        seqs, probs = [], []
        for a in range(0, x.shape[0], batch):
            sl = slice(a, min(a + batch, x.shape[0]))
            s, p = self.sample(x[sl], start=start, steer=steer_fn(sl) if steer_fn else None, record=record)
            seqs.append(s.cpu())
            if record:
                probs.append(p)
        return torch.cat(seqs), (torch.cat(probs) if record else None)


def window_steps(n_steps: int, k_frac: float, width_frac: float = 0.1) -> frozenset:
    """Euler steps i with k_frac <= i / n_steps < k_frac + width_frac."""
    return frozenset(i for i in range(n_steps) if k_frac - 1e-9 <= i / n_steps < k_frac + width_frac - 1e-9)


# ---- checks that need no weights (run by smoke) ----
def selftest_formulas(fm: DirichletFM, n: int = 64, length: int = 50) -> dict:
    """(1) torch c_factor against upstream's numpy version; (2) the closed-form guided probabilities against
    upstream's 4x4 solve, on random interior points."""
    g = torch.Generator().manual_seed(0)
    x = fm.prior(n, length, g)
    out = {}
    for a in (1.0, 1.5, 3.0, 7.9):
        up = torch.from_numpy(fm.condflow.c_factor(x.cpu().numpy(), a)).to(x)
        mode, fm.cfactor_mode = fm.cfactor_mode, "torch"
        ours = fm.c_factor(x, a)
        fm.cfactor_mode = mode
        m = torch.isfinite(up) & (up.abs() < 1e6)
        out[f"cfactor_max_rel_err_alpha{a}"] = float(((ours - up).abs() / up.abs().clamp_min(1e-6))[m].max())
    p = fm.prior(n, length, g)
    s = torch.randn(x.shape, generator=g).to(x)
    s = s - s.mean(-1, keepdim=True)
    alpha = 2.5 + 1e-4
    mats = (alpha - 1) * (torch.eye(K).to(x)[None, :] / x[..., None])             # upstream get_cls_guided_flow
    mats = mats - mats.mean(2)[:, :, None, :]
    score = torch.einsum("ijkl,ijl->ijk", mats, p)
    guided = s + score
    Q = mats.clone()
    Q[:, :, -1, :] = 1.0
    gg = guided.clone()
    gg[:, :, -1] = 1.0
    up = torch.linalg.solve(Q.double(), gg.double())
    ours = (p + x * (s - (x * s).sum(-1, keepdim=True)) / (alpha - 1.0)).double()
    out["guided_probs_max_abs_err"] = float((up - ours).abs().max())
    return out
