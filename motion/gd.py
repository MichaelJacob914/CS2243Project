"""Thin wrapper around the public GaitDynamics diffusion model (stanfordnmbl/GaitDynamics @ aea0e04).

Upstream supplies the network, the weights and the normalizer. The samplers here are ours, written to match
upstream's `inpaint_ddim_guided` (model/model.py) step for step, with two additions that upstream does not expose:
  * `guide_steps`: the set of sampling steps at which the gradient guidance acts (upstream: every step);
  * `start`: begin from a real window re-noised to sampling step `start` instead of from pure noise.

Facts about the model (read from the upstream code):
  * unconditional: DanceDecoder.forward ignores its condition argument; all control is by inpainting or guidance;
  * the network predicts the clean window x0 directly; 1000 training noise levels, linear beta schedule;
  * sampling: 50 deterministic DDIM steps on the grid 999, 979, ..., 19 (step index 0 is the noisiest);
  * a window is 150 frames (1.5 s at 100 Hz) x 63 channels, min-max normalised to [-1, 1].
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CKPT_SHA256 = "4d7718cfcdaf9d46ac494049451e2cd1605e47e6a150c07d5ccb2b6b846fbe92"
N_TRAIN_STEPS, N_SAMPLE_STEPS, WINDOW, G = 1000, 50, 150, 9.81

_KIN = [b + m for b in ("calcn_r", "calcn_l")
        for m in ("_force_vx", "_force_vy", "_force_vz", "_force_normed_cop_x", "_force_normed_cop_y", "_force_normed_cop_z")]
COLUMNS = (["pelvis_tx", "pelvis_ty", "pelvis_tz", "knee_angle_r", "ankle_angle_r", "subtalar_angle_r",
            "knee_angle_l", "ankle_angle_l", "subtalar_angle_l"] + _KIN
           + [f"{j}_{i}" for j in ("pelvis", "hip_r", "hip_l", "lumbar") for i in range(6)])
for _j in ("pelvis", "hip_r", "hip_l", "lumbar"):
    COLUMNS += [f"{_j}_{a}_angular_vel" for a in "xyz"]
COLUMNS += [f"{c}_vel" for c in list(COLUMNS)
            if not sum(t in c for t in ("force", "pelvis_", "_vel", "_0", "_1", "_2", "_3", "_4", "_5"))]
assert len(COLUMNS) == 63
IDX = {c: i for i, c in enumerate(COLUMNS)}
FORCE_COLS = [i for i, c in enumerate(COLUMNS) if "force" in c]            # forces and normed CoP, both feet
VEL_OR_FORCE_COLS = [i for i, c in enumerate(COLUMNS) if ("_vel" in c) or ("force" in c)]   # upstream "do not follow"
PELVIS_VEL_COLS = [IDX["pelvis_tx"], IDX["pelvis_ty"], IDX["pelvis_tz"]]
KINEMATIC_COLS = [i for i in range(63) if i not in FORCE_COLS]


class Normalizer:  # same fields as upstream's class; the checkpoint pickles an instance of it under __main__
    def __init__(self, scaler, cols_to_normalize):
        self.scaler, self.cols_to_normalize = scaler, cols_to_normalize


class GaitDiffusion:
    def __init__(self, gd_root: str, ckpt: str | None = None, device: str = "cpu"):
        gd_root = Path(gd_root)
        ckpt = Path(ckpt) if ckpt else gd_root / "example_usage" / "GaitDynamicsDiffusion.pt"
        sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
        if sha != CKPT_SHA256:
            raise RuntimeError(f"unexpected checkpoint hash {sha}")
        sys.path.insert(0, str(gd_root))
        # upstream data/osim_fk.py moves a tensor to cuda:0 at import time, which fails on a CPU node. The network
        # does not need forward kinematics, so a placeholder module stands in for it (upstream files untouched).
        import types

        def _unavailable(*_a, **_k):
            raise RuntimeError("upstream forward kinematics is not loaded in this wrapper")
        stub = types.ModuleType("data.osim_fk")
        stub.get_model_offsets = stub.forward_kinematics = _unavailable
        sys.modules.setdefault("data.osim_fk", stub)
        from data.scaler import MinMaxScaler            # upstream, pure torch
        from model.dance_decoder import DanceDecoder    # upstream network
        main = sys.modules["__main__"]                  # the pickle refers to __main__.MinMaxScaler / Normalizer
        main.MinMaxScaler, main.Normalizer = MinMaxScaler, Normalizer
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        self.device = torch.device(device)
        net = DanceDecoder(nfeats=63, seq_len=WINDOW, latent_dim=512, ff_size=1024, num_layers=8, num_heads=8,
                           dropout=0.1, activation=F.gelu)
        sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck["ema_state_dict"].items()}
        net.load_state_dict(sd)
        self.net = net.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        nz = ck["normalizer"]
        self.norm_cols = list(nz.cols_to_normalize)
        self.scale = nz.scaler.scale_.float().to(self.device)
        self.min = nz.scaler.min_.float().to(self.device)
        betas = torch.linspace(1e-4 ** 0.5, 2e-2 ** 0.5, N_TRAIN_STEPS, dtype=torch.float64) ** 2
        self.ac = torch.cumprod(1.0 - betas, 0).float().to(self.device)          # alphas_cumprod
        t = torch.linspace(-1, N_TRAIN_STEPS - 1, steps=N_SAMPLE_STEPS + 1).int().tolist()[::-1]
        self.times = t                                                            # 999, 979, ..., 19, -1

    # ---- units ----
    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone().to(self.device)
        x[..., self.norm_cols] = x[..., self.norm_cols] * self.scale + self.min
        return x

    def unnormalize(self, x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[..., self.norm_cols] = (x[..., self.norm_cols] - self.min) / self.scale
        return x

    # ---- diffusion pieces ----
    def q_sample(self, x0, t: int, noise):
        return self.ac[t].sqrt() * x0 + (1 - self.ac[t]).sqrt() * noise

    def predict(self, x, t: int):
        """Clean estimate x0_hat and implied noise at noise level t."""
        tt = torch.full((x.shape[0],), t, device=self.device, dtype=torch.long)
        x0 = self.net(x, None, tt)
        eps = ((1.0 / self.ac[t]).sqrt() * x - x0) / (1.0 / self.ac[t] - 1).sqrt()
        return x0, eps

    def with_net(self, net):
        """A copy of this sampler (same schedule, same code path) with another clean-estimate predictor."""
        import copy
        m = copy.copy(self)
        m.net = net
        return m

    def with_times(self, times):
        """A copy of this sampler on another grid of noise levels (strictly decreasing ints, ending with -1)."""
        import copy
        assert times[-1] == -1 and all(a > b for a, b in zip(times[:-1], times[1:])), "bad time grid"
        m = copy.copy(self)
        m.times = list(times)
        return m

    def sample(self, n: int | None = None, *, value=None, mask=None, start: int = 0, x_ref=None,
               guide=None, guide_steps=(), n_guided: int = 5, guide_lr: float = 0.02, guides=(),
               x_T=None, renoise0: bool = False, generator: torch.Generator | None = None,
               return_x0s: bool = False):
        """DDIM sampling (eta 0) in normalised space.

        value, mask : inpainting. Channels with mask 1 are overwritten after every step with a noised copy of
                      `value` (upstream's replacement inpainting); the final sample carries `value` exactly.
        start, x_ref: start from `x_ref` re-noised to sampling step `start` (0 = pure noise, the default).
        guide       : callable x0_hat -> per-sample loss (B,). At every step in `guide_steps` the current x takes
                      `n_guided` gradient steps of size `guide_lr` on the summed loss (upstream's guidance form).
        guides      : further guidance terms, each a dict {"fn", "steps", "lr", "n"}, applied in order at their steps.
        x_T         : explicit starting noise (B, 150, 63) for start = 0.
        """
        dev = self.device

        def randn(shape):
            return torch.randn(shape, generator=generator, device="cpu").to(dev)

        if x_ref is not None:
            x_ref = x_ref.to(dev)
            n = x_ref.shape[0]
        elif value is not None:
            n = value.shape[0]
        shape = (n, WINDOW, 63)
        if start > 0 or renoise0:           # renoise0: step 0 from x_ref noised to the top level (t = 999), not pure noise
            assert x_ref is not None, "start > 0 needs x_ref"
            x = self.q_sample(x_ref, self.times[start], randn(shape))
        elif x_T is not None:
            x = x_T.to(dev)
            shape = tuple(x.shape)
        else:
            x = randn(shape)
        if mask is not None:
            mask, value = mask.to(dev).float(), value.to(dev)
        terms = [{"fn": guide, "steps": set(guide_steps), "lr": guide_lr, "n": n_guided}] if guide is not None else []
        terms += [{"fn": g["fn"], "steps": set(g["steps"]), "lr": g.get("lr", 0.02), "n": g.get("n", 5)} for g in guides]
        x0s = []
        for i in range(start, len(self.times) - 1):               # 50 steps by default; with_times() gives other grids
            t, t_next = self.times[i], self.times[i + 1]
            for g in terms:
                if i not in g["steps"]:
                    continue
                for _ in range(g["n"]):
                    x = x.detach().requires_grad_(True)
                    with torch.enable_grad():
                        x0, _ = self.predict(x, t)
                        loss = g["fn"](x0).sum()
                    grad, = torch.autograd.grad(loss, x)
                    x = (x - g["lr"] * grad).detach()
            with torch.no_grad():
                x0, eps = self.predict(x, t)
                if return_x0s:
                    x0s.append(x0.cpu())
                if t_next < 0:
                    x = x0
                    if mask is not None:
                        x = value * mask + (1 - mask) * x
                    break
                x = x0 * self.ac[t_next].sqrt() + (1 - self.ac[t_next]).sqrt() * eps
                if mask is not None:
                    x = self.q_sample(value, t_next, randn(shape)) * mask + (1 - mask) * x
        return (x, torch.stack(x0s, 1)) if return_x0s else x


def anchor_guide(value: torch.Tensor, thd: torch.Tensor, weight: torch.Tensor):
    """Upstream's guidance loss: hinge on the distance of x0_hat from a reference window, per channel."""
    def f(x0):
        return (torch.relu((x0 - value).abs() - thd) * weight).sum(dim=(1, 2))
    return f


# ---- features of unnormalised windows (numpy, (B, 150, 63)) ----
def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 1e-12 else 0.0


_STEP_PAIRS = (("knee_angle_r", "knee_angle_l"), ("calcn_r_force_vy", "calcn_l_force_vy"))


def step_time(win: np.ndarray, fs: float = 100.0, lo: int = 20, hi: int = 110) -> np.ndarray:
    """Step time in s, one value per sequence in `win` (B, T, 63); T may be a 1.5 s window or a whole clip.

    In gait the left leg repeats the right leg half a stride later, so the correlation between a right-leg signal
    and the left-leg signal shifted by `lag` peaks at the step time. Uses knee angle and vertical force, both
    directions. A 1.5 s window holds only about 1.3 walking strides, which is why this uses the half period and
    not the stride autocorrelation. Returns NaN when there is no clear interior peak (for example standing)."""
    out = np.full(win.shape[0], np.nan)
    hi = min(hi, win.shape[1] - 30)
    for b in range(win.shape[0]):
        cc = np.zeros(hi - lo + 1)
        for cr, cl in _STEP_PAIRS:
            r, l = win[b, :, IDX[cr]], win[b, :, IDX[cl]]
            cc += np.array([0.5 * (_pearson(r[:-g], l[g:]) + _pearson(l[:-g], r[g:])) for g in range(lo, hi + 1)])
        cc /= len(_STEP_PAIRS)
        peaks = [k for k in range(1, len(cc) - 1) if cc[k] >= cc[k - 1] and cc[k] >= cc[k + 1]]
        if not peaks or max(cc[k] for k in peaks) < 0.3:
            continue
        top = max(cc[k] for k in peaks)
        k = next(k for k in peaks if cc[k] >= 0.8 * top)          # first strong peak: T/2, not 3T/2
        d = cc[k - 1] - 2 * cc[k] + cc[k + 1]
        off = 0.5 * (cc[k - 1] - cc[k + 1]) / d if abs(d) > 1e-12 else 0.0
        out[b] = (lo + k + off) / fs
    return out


def lumbar_bending(win: np.ndarray) -> np.ndarray:
    """Medial-lateral trunk angle in rad, (B, T): the X angle of the lumbar joint rotation in upstream's ZXY order
    (lumbar_extension, lumbar_bending, lumbar_rotation), recovered from the 6-number rotation channels."""
    a1 = win[..., [IDX[f"lumbar_{i}"] for i in range(3)]]
    a2 = win[..., [IDX[f"lumbar_{i}"] for i in range(3, 6)]]
    b1 = a1 / np.maximum(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-9)
    b2 = a2 - (b1 * a2).sum(-1, keepdims=True) * b1
    b2 = b2 / np.maximum(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-9)
    b3 = np.cross(b1, b2)
    return np.arcsin(np.clip(b3[..., 1], -1.0, 1.0))             # matrix rows are b1, b2, b3; central angle = asin(M[2, 1])


def stride_phase(win: np.ndarray) -> np.ndarray:
    """(B, 2): cosine and sine of the phase of the strongest oscillation of the right knee angle in the window.
    A circular feature (where in the stride the window starts), returned as a unit vector."""
    k = win[:, :, IDX["knee_angle_r"]]
    spec = np.fft.rfft(k - k.mean(1, keepdims=True), axis=1)[:, 1:8]         # 0.67 to 4.7 Hz
    top = spec[np.arange(len(k)), np.abs(spec).argmax(1)]
    ang = np.angle(top)
    return np.stack([np.cos(ang), np.sin(ang)], 1)


def features(win: np.ndarray, height_m=None, force_thd: float = 1.0) -> dict:
    """Per-window features. Forces are in N per kg (upstream units), so 9.81 = one body weight; a foot counts as
    on the ground above 1 N per kg (about 10 % of body weight, upstream's stance threshold).
    speed is in heights per second unless height_m is given (then m/s)."""
    fr, fl = win[:, :, IDX["calcn_r_force_vy"]], win[:, :, IDX["calcn_l_force_vy"]]
    speed = win[:, :, IDX["pelvis_tx"]].mean(1)
    if height_m is not None:
        speed = speed * np.asarray(height_m)
    step = step_time(win)
    return {
        "speed": speed,
        "step_time_s": step,
        "cadence_spm": 60.0 / step,
        "stride_length": speed * 2.0 * step,
        "peak_vgrf_bw": np.maximum(fr.max(1), fl.max(1)) / G,
        "flight_frac": ((fr < force_thd) & (fl < force_thd)).mean(1),
        "double_support_frac": ((fr > force_thd) & (fl > force_thd)).mean(1),
        "knee_rom_deg": np.rad2deg(win[:, :, IDX["knee_angle_r"]].max(1) - win[:, :, IDX["knee_angle_r"]].min(1)),
        "neg_vgrf_frac": ((fr < -force_thd) | (fl < -force_thd)).mean(1),
        "stance_frac": 0.5 * ((fr > force_thd).mean(1) + (fl > force_thd).mean(1)),
        "loading_rate_bw_s": np.maximum(np.diff(fr, axis=1).max(1), np.diff(fl, axis=1).max(1)) * 100.0 / G,
        "mean_vgrf_bw": (fr + fl).mean(1) / G,
        "contact_switches": (np.abs(np.diff((fr > force_thd).astype(int), axis=1)).sum(1)
                             + np.abs(np.diff((fl > force_thd).astype(int), axis=1)).sum(1)).astype(float),
        "trunk_sway_deg": np.rad2deg(np.ptp(lumbar_bending(win), axis=1)) / 2.0,
        "knee_jerk": np.sqrt((np.diff(win[:, :, [IDX["knee_angle_r"], IDX["knee_angle_l"]]], n=2, axis=1) ** 2).mean((1, 2))),
    }


def newton_residual(win: np.ndarray, height_m, fs: float = 100.0, smooth: int = 11) -> np.ndarray:
    """Force-motion consistency per window, in m/s^2 (lower = more consistent): RMS of
    (total vertical ground force per kg - g) - (vertical acceleration of the pelvis), both smoothed over ~0.1 s.
    The pelvis is not the centre of mass, so real clips do not reach zero; use them as the reference level."""
    h = np.broadcast_to(np.asarray(height_m, dtype=np.float64), (win.shape[0],))
    vy = win[:, :, IDX["pelvis_ty"]] * h[:, None]
    acc = np.gradient(vy, axis=1) * fs
    f = win[:, :, IDX["calcn_r_force_vy"]] + win[:, :, IDX["calcn_l_force_vy"]] - G
    ker = np.ones(smooth) / smooth
    sm = lambda a: np.stack([np.convolve(r, ker, mode="valid") for r in a])
    return np.sqrt(np.mean((sm(f) - sm(acc)) ** 2, axis=1))


def load_clip(npz_path: str) -> tuple[np.ndarray, dict]:
    """A cached clip from our converter (7_baselines/gaitdynamics/gd_features.py) in upstream units.
    The cache stores forces in body weights; upstream uses N per kg, i.e. a factor g on the 12 force/CoP channels."""
    import json
    d = np.load(npz_path, allow_pickle=True)
    s = d["states"].astype(np.float32).copy()
    s[:, FORCE_COLS] *= G
    return s, json.loads(str(d["meta"]))


class GaussX0(torch.nn.Module):
    """Exact clean-estimate predictor of a Gaussian N(mu, Sigma) on flattened windows, called like the network:
    E[x0 | x_t] = mu + Sigma sqrt(ab) (ab Sigma + (1 - ab) I)^-1 (x_t - sqrt(ab) mu), evaluated in Sigma's eigenbasis.
    Sigma is the sample covariance of `samples` (N, 150, 63), kept to its top `rank` eigen-directions (the rest are
    zero-variance). Running the unchanged sampler with this predictor is the Gaussian baseline of exp14."""

    def __init__(self, samples: torch.Tensor, ac: torch.Tensor, rank: int = 2048):
        super().__init__()
        X = samples.reshape(len(samples), -1).double()
        mu = X.mean(0)
        _, sv, Vt = torch.linalg.svd(X - mu, full_matrices=False)
        k = min(rank, len(sv))
        self.register_buffer("mu", mu.float())
        self.register_buffer("lam", (sv[:k] ** 2 / (len(X) - 1)).float())
        self.register_buffer("V", Vt[:k].float())                 # (k, D), orthonormal rows
        self.register_buffer("ac", ac.float().cpu())

    def forward(self, x, cond, tt):
        ab = self.ac[tt[0]]
        u = (x.reshape(len(x), -1) - ab.sqrt() * self.mu) @ self.V.T
        c = ab.sqrt() * self.lam / (ab * self.lam + 1 - ab) * u
        return (self.mu + c @ self.V).view(x.shape)

    def draw(self, n: int, generator=None):
        z = torch.randn((n, len(self.lam)), generator=generator, device="cpu").to(self.mu.device)
        return (self.mu + (z * self.lam.sqrt()) @ self.V).view(n, WINDOW, 63)


def dct_bands(x: torch.Tensor) -> dict:
    """Linear features of normalised windows (B, 150, 63): the time-average of every channel, and the DCT
    coefficients along time in three bands (slow 1-4, middle 5-19, fast 20-74). Returned flattened, (B, d)."""
    T = x.shape[1]
    n = torch.arange(T, dtype=torch.float32, device=x.device)
    k = torch.arange(75, dtype=torch.float32, device=x.device)
    basis = torch.cos(torch.pi / T * (n[None, :] + 0.5) * k[:, None]) * (2.0 / T) ** 0.5       # (75, T)
    c = torch.einsum("kt,btc->bkc", basis, x.float())
    return {"mean": c[:, 0], "slow": c[:, 1:5].flatten(1), "middle": c[:, 5:20].flatten(1), "fast": c[:, 20:75].flatten(1)}
