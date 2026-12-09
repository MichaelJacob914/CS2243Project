"""Nominal finite-DDIM terminal bandit; no oracle or margin is exposed to the learner."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "trajectory_pilot"))
import pilot


SEEDS = {
    "training": [2243200, 2243201, 2243202, 2243203, 2243204],
    "lower_anchor": 2243210, "witness_fit": 2243211, "witness_test": 2243212,
    "curves": 2243220, "final": 2243221, "geometry": 2243222,
    "diagnostics": 2243230, "benchmark": 2243240, "unit_test": 2243250,
}


def make_contexts(seed, n, device="cpu", balanced=False, geometry=(.25, .35, .05),
                  magnitudes=(.10, .30)):
    """First five columns describe the known task, last two columns actual N(0,I)."""
    rng = np.random.default_rng(seed)
    tasks = [(side, sign * mag) for side in (-1, 1)
             for mag in magnitudes for sign in (-1, 1)]
    ids = np.repeat(np.arange(len(tasks)), n) if balanced else rng.integers(len(tasks), size=n)
    task = np.asarray(tasks)[ids]
    z = rng.standard_normal((len(ids), 2))
    d, b, tol = geometry
    # Fixed scales, not fitted on evaluation banks.
    obs = np.column_stack((task[:, 0], task[:, 1] / .25, np.full(len(z), d / .25),
                           np.full(len(z), b / .35), np.full(len(z), tol / .05), z))
    return torch.as_tensor(obs, dtype=torch.float32, device=device)


def success(obs, coeff):
    r, e = coeff.unbind(-1)
    safe = .8 * obs[:, 0] * r * (1 - .25 * obs[:, 2]) > .35 * obs[:, 3]
    precise = (.25 * e - .25 * obs[:, 1]).abs() <= .05 * obs[:, 4]
    return (safe & precise).float()


class Decoder:
    """Double-precision pilot transports at tabulation; FP32 network/decoder outputs.

    Interpolate only the smooth route suffix. Exact exterior tails are evaluated
    on CPU rather than clipping the state. Endpoint is linear, not interpolated.
    """
    def __init__(self, k, device, arm="native", bound=1.):
        self.grid = pilot.Grid(20)
        self.k = k
        self.arm = arm
        self.bound = bound
        self.s = float(np.sqrt(1 - self.grid.a[k])) if k else 1.
        self.device = torch.device(device)
        self.delta = 1 / 4096
        self.extent = 12
        xs = np.arange(-self.extent, self.extent + self.delta / 2, self.delta)
        self.table = torch.as_tensor(self.grid.route(xs, k, 20),
                                     dtype=torch.float32, device=device)

    def prepare(self, obs):
        z = obs[:, -2:].detach().cpu().double().numpy()
        g, k = self.grid, self.k
        u = np.column_stack((g.route(z[:, 0], 0, k), g.prefix_e[k] * z[:, 1]))
        c = np.zeros_like(z)
        if k:
            c[:, 0] = g.center(z[:, 0], k, True)
            c[:, 1] = np.sqrt(g.a[k] * g.a[k-1]) * g.prefix_e[k-1] * z[:, 1]
        return torch.as_tensor(np.column_stack((u, c)), dtype=torch.float32, device=self.device)

    def suffix(self, y):
        r, e = y.unbind(-1)
        idx = torch.floor(r / self.delta).long()
        offset = self.extent * 4096
        left = (idx + offset).clamp(0, self.table.numel() - 2)
        frac = r / self.delta - (left - offset)
        out = torch.lerp(self.table[left], self.table[left + 1], frac)
        # Gaussian proposals are unbounded. The asymptotic extrapolation above
        # is not used as an out-of-table sampler result.
        tail = r.abs() > self.extent
        if tail.any():
            exact = self.grid.route(r[tail].detach().cpu().double().numpy(), self.k, 20)
            out[tail] = torch.as_tensor(exact, dtype=r.dtype, device=r.device)
        return torch.stack((out, e * self.grid.suffix_e[self.k]), dim=-1)

    def decode(self, prepared, command):
        u, c = prepared.split(2, dim=-1)
        if self.arm == "physical":
            return self.suffix(u + self.bound * command)
        return self.suffix(c + self.s * self.bound * command)

    def base(self, prepared):
        return self.suffix(prepared[:, :2])
