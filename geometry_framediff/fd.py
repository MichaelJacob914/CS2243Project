"""Thin wrapper around the public FrameDiff model (jasonkyuyim/se3_diffusion @ 53359d7, weights/paper_weights.pth).

Upstream supplies the network, the weights, the noise schedules and the IGSO(3) tables. The sampler here is ours,
written to match upstream's `Experiment.inference_fn` + `SE3Diffuser.reverse` step for step (checked by
`--selftest` against upstream's own numpy step with identical noise), with three additions upstream does not have:
  * the clean estimate x0_hat (the network's predicted frames) is returned at every step;
  * `renoise`: a finished backbone is pushed to the input of sampling step k with the model's own forward process
    (translations: VP-SDE marginal; rotations: right-multiplication by an IGSO(3) draw);
  * gradient guidance on the translations at a chosen set of steps.

Facts about the model (read from the upstream code and configs):
  * a backbone is L rigid frames (unit quaternion + translation = CA position in Angstrom); no sequence;
  * the network predicts the CLEAN frames directly; both scores are computed from that prediction;
  * translations: VP-SDE with b(t) = 0.1 + 19.9 t on coordinates scaled by 0.1; rotations: IGSO(3), sigma(t)
    logarithmic between 0.1 and 1.5; continuous t in [min_t, 1];
  * sampling: num_t Euler-Maruyama steps on t = linspace(min_t, 1, num_t) reversed, dt = 1 / num_t, the noise of
    every step multiplied by noise_scale; the LAST step returns the network's clean prediction as the sample;
  * inference defaults (config/inference.yaml): num_t 500, min_t 0.01, noise_scale 0.1 (a low-temperature sampler);
  * self-conditioning: the previous step's predicted CA positions are fed back as a distogram; the chain starts
    with one extra network call at t = 1 to fill it.
Step index k = 0 is the noisiest step (input t = 1); k = T - 1 is the last one (input t = min_t).
"""
from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

CKPT_SHA256 = "b9837036e673e9e4b1e3091e88b300e0f9bef5ac961d4aa08e77e5b75c9eb081"
MIN_T, NOISE_SCALE, NUM_T_DEFAULT = 0.01, 0.1, 500


def rotvec_to_quat(v: torch.Tensor) -> torch.Tensor:
    """Axis-angle vectors (..., 3) to unit quaternions (..., 4), real part first."""
    ang = torch.linalg.norm(v, dim=-1, keepdim=True)
    half = 0.5 * ang
    k = torch.where(ang > 1e-8, torch.sin(half) / ang.clamp_min(1e-8), 0.5 - ang * ang / 48.0)
    return torch.cat([torch.cos(half), k * v], dim=-1)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], dim=-1)


class Streams:
    """One independent random stream per sample, so that a sample's noise does not depend on the batch it is in."""

    def __init__(self, seed: int, ids):
        self.gens = [np.random.default_rng([int(seed), int(i)]) for i in ids]

    def normal(self, shape, device) -> torch.Tensor:
        return torch.from_numpy(np.stack([g.standard_normal(shape) for g in self.gens])).float().to(device)

    def uniform(self, shape, device) -> torch.Tensor:
        return torch.from_numpy(np.stack([g.random(shape) for g in self.gens])).float().to(device)

    def sub(self, sl) -> "Streams":
        s = Streams.__new__(Streams)
        s.gens = self.gens[sl]
        return s


class FrameDiff:
    def __init__(self, fd_root: str, cache_dir: str, device: str = "cpu", weights: str | None = None):
        fd_root = Path(fd_root).resolve()
        weights = Path(weights) if weights else fd_root / "weights" / "paper_weights.pth"
        sha = hashlib.sha256(weights.read_bytes()).hexdigest()
        if sha != CKPT_SHA256:
            raise RuntimeError(f"unexpected checkpoint hash {sha}")
        sys.path.insert(0, str(fd_root))
        from omegaconf import OmegaConf
        from data import se3_diffuser                   # upstream
        from model import score_network                 # upstream
        from openfold.utils import rigid_utils as ru    # upstream's vendored copy
        self.ru = ru
        conf = OmegaConf.load(fd_root / "config" / "base.yaml")       # upstream inference: base config ...
        ck = torch.load(weights, map_location="cpu", weights_only=False)
        conf.model = OmegaConf.merge(conf.model, ck["conf"].model)    # ... with the checkpoint's model section
        os.makedirs(cache_dir, exist_ok=True)
        conf.diffuser.so3.cache_dir = str(cache_dir)
        self.conf = conf
        self.ckpt_diffuser_conf = OmegaConf.to_container(ck["conf"].diffuser, resolve=False)
        self.diffuser = se3_diffuser.SE3Diffuser(conf.diffuser)
        self.r3, self.so3 = self.diffuser._r3_diffuser, self.diffuser._so3_diffuser
        net = score_network.ScoreNetwork(conf.model, self.diffuser)
        net.load_state_dict({k.replace("module.", ""): v for k, v in ck["model"].items()})
        self.device = torch.device(device)
        self.net = net.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.cs = float(conf.diffuser.r3.coordinate_scaling)
        self.min_b, self.max_b = float(conf.diffuser.r3.min_b), float(conf.diffuser.r3.max_b)

    # ---- schedule ----
    @staticmethod
    def times(T: int) -> np.ndarray:
        """Input time of sampling step k = 0 .. T-1 (upstream: np.linspace(min_t, 1, num_t)[::-1])."""
        return np.linspace(MIN_T, 1.0, T)[::-1].copy()

    def b(self, t: float) -> float:
        return self.min_b + t * (self.max_b - self.min_b)

    def marginal_b(self, t: float) -> float:
        return t * self.min_b + 0.5 * t * t * (self.max_b - self.min_b)

    def signal_noise(self, t: float):
        """x_t = a * x_0 + s * eps in scaled coordinates."""
        mb = self.marginal_b(t)
        return math.exp(-0.5 * mb), math.sqrt(1.0 - math.exp(-mb))

    # ---- network ----
    def predict(self, q, x, t: float, sc) -> dict:
        """Clean frames and scores for noisy frames (q: (B, L, 4), x: (B, L, 3) Angstrom) at time t.
        Same computation as upstream ScoreNetwork.forward without the all-atom backbone reconstruction."""
        B, L = x.shape[:2]
        dev = x.device
        tt = torch.full((B,), float(t), device=dev, dtype=torch.float32)
        ones = torch.ones((B, L), device=dev)
        feats = {"res_mask": ones, "fixed_mask": torch.zeros_like(ones), "t": tt,
                 "seq_idx": torch.arange(1, L + 1, device=dev)[None].expand(B, L),
                 "rigids_t": torch.cat([q, x], dim=-1), "sc_ca_t": sc,
                 "torsion_angles_sin_cos": torch.zeros((B, L, 7, 2), device=dev)}
        node, edge = self.net.embedding_layer(seq_idx=feats["seq_idx"], t=tt, fixed_mask=feats["fixed_mask"],
                                              self_conditioning_ca=sc)
        out = self.net.score_model(node, edge, feats)
        rig = out["final_rigids"]
        return {"q0": rig.get_rots().get_quats().float(), "x0": rig.get_trans().float(),
                "rot_score": out["rot_score"].float(), "trans_score": out["trans_score"].float()}

    # ---- one reverse step (upstream SE3Diffuser.reverse, in torch) ----
    def step(self, q, x, rot_score, trans_score, t: float, dt: float, z_rot, z_trans, noise_scale: float):
        bt = self.b(t)
        g = math.sqrt(bt)
        xs = x * self.cs
        perturb = (-0.5 * bt * xs - bt * trans_score) * dt + g * math.sqrt(dt) * noise_scale * z_trans
        xs = xs - perturb
        xs = xs - xs.mean(dim=-2, keepdim=True)
        gr = float(self.so3.diffusion_coef(t))
        pr = (gr ** 2) * rot_score * dt + gr * math.sqrt(dt) * noise_scale * z_rot
        qn = quat_mul(q, rotvec_to_quat(pr))
        return qn / torch.linalg.norm(qn, dim=-1, keepdim=True), xs / self.cs

    # ---- start points ----
    def igso3_rotvec(self, t: float, z, u):
        """IGSO(3) draw at time t from a normal (B, L, 3) and a uniform (B, L) (upstream SO3Diffuser.sample)."""
        axis = z / torch.linalg.norm(z, dim=-1, keepdim=True)
        ang = np.interp(u.cpu().numpy().ravel(), self.so3._cdf[self.so3.t_to_idx(t)], self.so3.discrete_omega)
        return axis * torch.from_numpy(ang).float().to(z.device).reshape(u.shape)[..., None]

    def init_noise(self, streams: Streams, L: int):
        """Reference sample (upstream sample_ref): unit normal in scaled coordinates, IGSO(3) at t = 1."""
        dev = self.device
        x = streams.normal((L, 3), dev) / self.cs
        q = rotvec_to_quat(self.igso3_rotvec(1.0, streams.normal((L, 3), dev), streams.uniform((L,), dev)))
        return q, x

    def renoise(self, q0, x0, t: float, streams: Streams):
        """Forward marginal at time t of finished frames (upstream forward_marginal)."""
        dev = self.device
        a, s = self.signal_noise(t)
        x0 = x0 - x0.mean(dim=-2, keepdim=True)
        x = (a * x0 * self.cs + s * streams.normal(x0.shape[1:], dev)) / self.cs
        v = self.igso3_rotvec(t, streams.normal(x0.shape[1:], dev), streams.uniform(x0.shape[1:2], dev))
        q = quat_mul(q0, rotvec_to_quat(v))
        return q / torch.linalg.norm(q, dim=-1, keepdim=True), x

    # ---- the sampler ----
    def run(self, q, x, streams: Streams, T: int, k0: int = 0, noise_scale: float = NOISE_SCALE,
            guide=None, guide_steps=(), guide_scale: float = 0.0, return_x0s: bool = False,
            guide_mode: str = "grad", guide_lookahead: int = 0):
        """Sampling steps k0 .. T-1 from the state (q, x) at the input of step k0.

        guide: callable(x0_hat (B, L, 3), sample slice) -> per-sample loss (B,). At every step in `guide_steps`
        the translations first move by -guide_scale * d loss / d x_t (gradient through the network, rotations
        and the self-conditioning input held fixed), are re-centred, and then the ordinary step runs.
        guide_mode: "grad" (default). Controls: "flip" moves UP the gradient (away from the goal) by the same
        amount; "random" moves by a random direction with the same per-sample norm as the gradient step.
        guide_lookahead: n > 0 evaluates the loss on the clean estimate reached after n further noise-free sampling
        steps from x_t (gradient through the translations of those steps; rotations and self-conditioning carried
        along without gradient) instead of on the clean estimate at x_t itself. The step keeps the per-sample NORM
        of the ordinary one-step gradient, so only its direction changes."""
        dev = self.device
        ts, dt = self.times(T), 1.0 / T
        guide_steps = set(int(k) for k in guide_steps)
        q, x = q.to(dev), x.to(dev)
        B, L = x.shape[:2]
        with torch.no_grad():
            sc = self.predict(q, x, float(ts[k0]), torch.zeros((B, L, 3), device=dev))["x0"]
        x0s, q0s = [], []
        for k in range(k0, T):
            t = float(ts[k])
            if guide is not None and guide_scale > 0 and k in guide_steps:
                xg = x.detach().requires_grad_(True)
                with torch.enable_grad():
                    loss = guide(self.predict(q, xg, t, sc)["x0"]).sum()
                grad, = torch.autograd.grad(loss, xg)
                grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
                n_la = min(int(guide_lookahead), T - 1 - k)
                if n_la > 0:
                    xg = x.detach().requires_grad_(True)
                    with torch.enable_grad():
                        qq, xx, ss = q, xg, sc
                        for j in range(k, k + n_la):
                            o = self.predict(qq, xx, float(ts[j]), ss)
                            zero = torch.zeros_like(xx)
                            qq, xx = self.step(qq, xx, o["rot_score"].detach(), o["trans_score"], float(ts[j]), dt,
                                               zero, zero, 0.0)
                            qq, ss = qq.detach(), o["x0"].detach()
                        loss = guide(self.predict(qq, xx, float(ts[k + n_la]), ss)["x0"]).sum()
                    gl, = torch.autograd.grad(loss, xg)
                    gl = torch.nan_to_num(gl, nan=0.0, posinf=0.0, neginf=0.0)
                    grad = gl * (grad.flatten(1).norm(dim=1) / gl.flatten(1).norm(dim=1).clamp_min(1e-20))[:, None, None]
                if guide_mode == "flip":
                    grad = -grad
                elif guide_mode == "random":
                    gen = torch.Generator(device="cpu").manual_seed(1000003 * k + 17)
                    rnd = torch.randn(grad.shape, generator=gen).to(dev)
                    rnd = rnd - rnd.mean(dim=-2, keepdim=True)
                    grad = rnd * (grad.flatten(1).norm(dim=1) / rnd.flatten(1).norm(dim=1).clamp_min(1e-20))[:, None, None]
                elif guide_mode != "grad":
                    raise ValueError(guide_mode)
                x = (x - guide_scale * grad).detach()
                x = x - x.mean(dim=-2, keepdim=True)
            with torch.no_grad():
                out = self.predict(q, x, t, sc)
                sc = out["x0"]
                if return_x0s:
                    x0s.append(out["x0"].cpu())
                    q0s.append(out["q0"].cpu())
                if k < T - 1:
                    z_rot, z_trans = streams.normal((L, 3), dev), streams.normal((L, 3), dev)
                    q, x = self.step(q, x, out["rot_score"], out["trans_score"], t, dt, z_rot, z_trans, noise_scale)
                else:
                    q, x = out["q0"], out["x0"]
        res = {"q": q.cpu(), "x": x.cpu()}
        if return_x0s:
            res["x0s"] = torch.stack(x0s, dim=1)        # (B, T - k0, L, 3) clean CA estimate at every step
            res["q0s"] = torch.stack(q0s, dim=1)        # (B, T - k0, L, 4) clean frame orientation at every step
        return res

    def sample(self, ids, L: int, T: int, seed: int, batch: int = 64, **kw):
        """Ordinary runs from pure noise for the sample ids `ids` (seed-matched across calls)."""
        return batched(lambda sl: self.run(*self.init_noise(Streams(seed, ids[sl]), L), Streams(seed + 1, ids[sl]), T,
                                           **{k: (v(sl) if k == "guide" and v is not None else v) for k, v in kw.items()}),
                       len(ids), batch)


def batched(fn, n: int, batch: int):
    """Run fn(slice) over batches and concatenate the tensors of the returned dicts. Halves the batch on CUDA
    out-of-memory (safe because every sample has its own random stream)."""
    out, i = {}, 0
    while i < n:
        sl = slice(i, min(i + batch, n))
        try:
            r = fn(sl)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            print(f"[fd] out of memory, batch -> {batch}", flush=True)
            continue
        for k, v in r.items():
            out.setdefault(k, []).append(v)
        i = sl.stop
    return {k: torch.cat(v, dim=0) for k, v in out.items()}


# -------------------------------------------------------------------------------------------------------------
def selftest(fd_root: str, cache: str) -> int:
    torch.manual_seed(0)
    m = FrameDiff(fd_root, cache, "cpu")
    print("diffuser (base.yaml):", dict(min_b=m.min_b, max_b=m.max_b, coordinate_scaling=m.cs,
                                         so3=[m.so3.min_sigma, m.so3.max_sigma, m.so3.schedule]))
    print("diffuser section stored in the checkpoint:", m.ckpt_diffuser_conf)
    print("parameters:", sum(p.numel() for p in m.net.parameters()))
    B, L, ok = 2, 40, True
    st = Streams(0, range(B))
    q, x = m.init_noise(st, L)
    sc = torch.zeros((B, L, 3))
    # 1. our network call against upstream's full forward
    t = 0.6
    ours = m.predict(q, x, t, sc)
    feats = {"res_mask": torch.ones((B, L)), "fixed_mask": torch.zeros((B, L)), "t": torch.full((B,), t),
             "seq_idx": torch.arange(1, L + 1)[None].expand(B, L), "rigids_t": torch.cat([q, x], -1), "sc_ca_t": sc,
             "torsion_angles_sin_cos": torch.zeros((B, L, 7, 2))}
    with torch.no_grad():
        up = m.net(feats)
    d1 = float((up["rigids"][..., 4:] - ours["x0"]).abs().max())
    d2 = float((up["trans_score"] - ours["trans_score"]).abs().max())
    d3 = float((up["rot_score"] - ours["rot_score"]).abs().max())
    print(f"1. network call vs upstream forward: max |dx0| {d1:.2e} A, |dtrans_score| {d2:.2e}, |drot_score| {d3:.2e}")
    ok &= d1 < 1e-4 and d2 < 1e-4 and d3 < 1e-3
    # 2. our reverse step against upstream's numpy step with the same noise
    ru = m.ru
    dt, ns = 1.0 / 100, 0.1
    rig = ru.Rigid(rots=ru.Rotation(quats=q.double(), normalize_quats=True), trans=x.double())
    np.random.seed(5)
    up_next = m.diffuser.reverse(rigid_t=rig, rot_score=ours["rot_score"].double().numpy(),
                                 trans_score=ours["trans_score"].double().numpy(), t=t, dt=dt,
                                 diffuse_mask=np.ones((B, L)), center=True, noise_scale=ns)
    np.random.seed(5)
    z_rot = torch.from_numpy(np.random.normal(size=(B, L, 3))).float()     # upstream draws rotations first
    z_trans = torch.from_numpy(np.random.normal(size=(B, L, 3))).float()
    qn, xn = m.step(q, x, ours["rot_score"], ours["trans_score"], t, dt, z_rot, z_trans, ns)
    r_ours = ru.Rotation(quats=qn.double(), normalize_quats=True).get_rot_mats()
    d4 = float((up_next.get_trans() - xn.double()).abs().max())
    d5 = float((up_next.get_rots().get_rot_mats() - r_ours).abs().max())
    print(f"2. reverse step vs upstream numpy step: max |dx| {d4:.2e} A, max |dR| {d5:.2e}")
    ok &= d4 < 1e-3 and d5 < 1e-4
    # 3. forward marginal statistics
    a, s = m.signal_noise(0.5)
    q2, x2 = m.renoise(q, x, 0.5, Streams(1, range(B)))
    print(f"3. forward marginal at t = 0.5: signal {a:.4f}, noise {s:.4f} (scaled); "
          f"sample std of x_t {float(x2.std()):.2f} A")
    # 4. a short run with and without guidance, clean estimates returned
    res = m.run(q, x, Streams(2, range(B)), T=8, return_x0s=True)
    ca = res["x"]
    dca = float((torch.linalg.norm(ca[:, 1:] - ca[:, :-1], dim=-1) - 3.8).abs().mean())
    rg = lambda p: torch.sqrt(((p - p.mean(-2, keepdim=True)) ** 2).sum(-1).mean(-1))
    res_g = m.run(q, x, Streams(2, range(B)), T=8, guide=lambda p: L * (rg(p) - 5.0) ** 2, guide_steps=range(8),
                  guide_scale=0.5)
    print(f"4. 8-step run: x0s {tuple(res['x0s'].shape)}, CA spacing error {dca:.2f} A, Rg {rg(ca).tolist()}, "
          f"Rg with guidance toward 5 A {rg(res_g['x']).tolist()}")
    ok &= bool(torch.isfinite(res_g["x"]).all()) and bool((rg(res_g["x"]) < rg(ca)).all())
    res2 = m.run(q, x, Streams(2, range(B)), T=8)
    d6 = float((res2["x"] - res["x"]).abs().max())
    print(f"5. same seed twice: max |dx| {d6:.2e}")
    ok &= d6 < 1e-4
    print("SELFTEST", "OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd-root", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(selftest(a.fd_root, a.cache) if a.selftest else 0)
