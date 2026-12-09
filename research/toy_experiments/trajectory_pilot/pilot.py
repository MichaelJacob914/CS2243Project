"""Oracle-only trajectory pilot. Run this file; no training or tuned parameters."""
from pathlib import Path
import csv
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mixture" / "src"))
import kernel  # repository sampler and the existing 100-level cosine schedule
from adsrl.sampler import steered_ddim_sample

TARGETS = (.10, .25, .29, .30, .31, .35)
BUDGETS = {"native": 1., "physical25": .25, "physical50": .5}
RHO = .75
R_MIN = .35 / (.8 * .75)
TOL = .05


def trajectory(coeff):
    s = np.arange(9) / 8
    r, e = coeff.T
    y = .8*r[:, None]*(1-abs(2*s-1)) + .25*e[:, None]*np.maximum(0, 4*s-3)
    return np.stack((np.broadcast_to(2*s-1, y.shape), y), axis=-1)


def predicates(vertices, side, goal):
    # Intersect each segment's x-domain with the slab, then test its y-range.
    x, y = vertices.transpose(2, 0, 1)
    lo = np.maximum(x[:, :-1], -.25)
    hi = np.minimum(x[:, 1:], .25)
    slope = np.diff(y) / np.diff(x)
    yl = y[:, :-1] + slope*(lo-x[:, :-1])
    yh = y[:, :-1] + slope*(hi-x[:, :-1])
    hit = (lo <= hi) & (np.minimum(yl, yh) <= .35) & (np.maximum(yl, yh) >= -.35)
    route = (~hit.any(axis=1)) & (side*y[:, 4] > 0)
    return route, abs(y[:, -1]-goal) <= TOL


def clean(y, a):
    v = 1-a*RHO
    m = np.sqrt(RHO)
    return (np.sqrt(a)*(1-RHO)*y + (1-a)*m*np.tanh(np.sqrt(a)*m*y/v))/v


def inverse(f, value):
    return brentq(lambda x: f(x)-value, -100., 100., xtol=1e-13)


def route_cdf(y, a):
    v = np.sqrt(1-a*RHO)
    m = np.sqrt(a*RHO)
    return (ndtr((y-m)/v)+ndtr((y+m)/v))/2


class Grid:
    def __init__(self, K):
        model = kernel.model(SimpleNamespace(m2=RHO, tau2=1-RHO), K)
        times = np.rint(np.linspace(95, 0, K)).astype(int)
        model.ddim_t = torch.tensor(times)
        aa = model.alphas_cumprod[model.ddim_t]
        model.ddim_alphas = aa
        model.ddim_alphas_prev = torch.cat([aa[1:], aa.new_ones(1)])
        model.ddim_sqrt_one_minus_alphas = (1-aa).sqrt()
        model.action_dim = 2

        def epsilon(x, t, cond=None):
            a = model.alphas_cumprod[t].view(-1, 1)
            r, e = x.unbind(dim=-1)
            v = 1-a*RHO
            m = (a*RHO).sqrt()
            return torch.stack(((r-m*torch.tanh(m*r/v))/v, e), dim=-1)*(1-a).sqrt()[..., None]

        model.network = epsilon
        self.model = model
        self.a = aa.numpy()
        self.b = np.r_[self.a[1:], 1.]
        self.K = K
        self.times = times
        step = np.sqrt(self.a*self.b)+np.sqrt((1-self.a)*(1-self.b))
        self.prefix_e = np.r_[1., np.cumprod(step)]
        self.suffix_e = np.cumprod(step[::-1])[::-1]

    def route(self, x, start, stop):
        for a, b in zip(self.a[start:stop], self.b[start:stop]):
            m = clean(x, a)
            x = np.sqrt(b)*m + np.sqrt((1-b)/(1-a))*(x-np.sqrt(a)*m)
        return x

    def center(self, z, k, native):
        if not native:
            return self.route(z, 0, k)
        if k == 0:
            return np.zeros_like(z)
        return np.sqrt(self.a[k])*clean(self.route(z, 0, k-1), self.a[k-1])


def oracle(grid, k, arm, limit=False):
    """Return P(route), Q(reverse), endpoint probabilities and MC event boundaries."""
    a = grid.a[k]
    native = arm == "native"
    radius = np.sqrt(1-a) if native and k else BUDGETS[arm]
    terminal = grid.a[-1]
    J = grid.suffix_e[k]
    if limit:
        # Exact probability flow started from N(0,I) at the same first alpha.
        # Express boundary events in normal-seed space, avoiding inverse CDF in tails.
        if limit == "fixed-tail":
            J = np.sqrt(terminal)
            last_boundary = inverse(lambda x: clean(x, terminal), R_MIN)
            rank = route_cdf(last_boundary, terminal)
        else:
            J = 1.
            rank = route_cdf(R_MIN, 1.)
        t = inverse(lambda x: route_cdf(x, a), rank)
        def boundary(x):
            if native and abs(x) >= np.sqrt(a)*clean(12., a):
                return np.copysign(np.inf, x)
            y = inverse(lambda u: np.sqrt(a)*clean(u, a), x) if native else x
            p = route_cdf(y, a)
            if p <= 1e-15 or p >= 1-1e-15:
                return -np.inf if p < .5 else np.inf
            return inverse(lambda z: route_cdf(z, grid.a[0]), p)
        ecoef = a if native else 1.
    else:
        t = inverse(lambda x: grid.route(x, k, grid.K), R_MIN)
        def boundary(x):
            f = lambda z: grid.center(z, k, native)
            # Clip only negligible normal tail probabilities, not sampler states.
            if x <= f(-12.):
                return -np.inf
            if x >= f(12.):
                return np.inf
            return inverse(f, x)
        ecoef = (np.sqrt(a*grid.a[k-1])*grid.prefix_e[k-1]
                 if native and k else grid.prefix_e[k])
    if native and not k:
        cut = -np.inf if radius > t else np.inf
        ecoef = 0.
    else:
        cut = boundary(t-radius)
    route = ndtr(-cut)
    reversal = max(0., 2*route-1)
    endpoints = []
    for target in TARGETS:
        lo = (target-TOL)/(.25*J)-radius
        hi = (target+TOL)/(.25*J)+radius
        if ecoef:
            bounds = (lo/ecoef, hi/ecoef)
        else:
            bounds = (-np.inf, np.inf) if lo <= 0 <= hi else (np.inf, np.inf)
        endpoints.append((ndtr(bounds[1])-ndtr(bounds[0]), *bounds))
    return route, reversal, endpoints, cut


def sampler_check(grid, k, arm, z, side, sign, mag):
    native = arm == "native"
    a = grid.a[k]
    r, e = z.T
    center = grid.center(r, k, native)
    base = np.column_stack((grid.route(r, 0, k), grid.prefix_e[k]*e))
    s = np.sqrt(1-a) if k else 1.
    absolute = np.zeros_like(z)
    if k:
        absolute[:, 0] = grid.center(r, k, True)
        absolute[:, 1] = np.sqrt(a*grid.a[k-1])*grid.prefix_e[k-1]*e
    origin = absolute if native else base
    radius = s if native else BUDGETS[arm]
    # Maximum clearance in requested direction. Choose midpoint of endpoint
    # intersection to avoid accidental equality at the aperture under roundoff.
    goal = sign*mag
    J = grid.suffix_e[k]
    lo = np.maximum(origin[:, 1]-radius, (goal-TOL)/(.25*J))
    hi = np.minimum(origin[:, 1]+radius, (goal+TOL)/(.25*J))
    y_e = np.clip((lo+hi)/2, origin[:, 1]-radius, origin[:, 1]+radius)
    y_r = center+side*radius
    y = np.column_stack((y_r, y_e))
    w = torch.from_numpy(((y-absolute)/s)[:, None, :])
    out = steered_ddim_sample(grid.model, {}, torch.from_numpy(z[:, None, :]), k, w)
    output = out[:, 0, :].numpy()
    predicted = np.column_stack((grid.route(y_r, k, grid.K), J*y_e))
    err = np.max(abs(output-predicted))
    route, end = predicates(trajectory(output), side, goal)
    _, _, endpoints, cut = oracle(grid, k, arm)
    lo_z, hi_z = endpoints[TARGETS.index(mag)][1:]
    misses = np.count_nonzero(route != (side*r > cut)) + np.count_nonzero(
        end != ((sign*e >= lo_z) & (sign*e <= hi_z)))
    assert err < 1e-10 and misses == 0, (err, misses, k, arm)
    return err


def write(name, rows):
    with (HERE/name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def gaussian_control(grid):
    """Same path geometry and covariance, but a Gaussian rather than two route components."""
    rows = []
    for k, a in enumerate(grid.a):
        J = grid.suffix_e[k]
        r = np.sqrt(1-a) if k else 1.
        c = np.sqrt(a*grid.a[k-1])*grid.prefix_e[k-1] if k else 0.
        route = ndtr((r-R_MIN/J)/c) if k else float(r*J > R_MIN)
        rows.append(dict(k=k, t=grid.times[k], Q=max(0., 2*route-1), route=route))
    return rows


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(2243)
    z = rng.normal(size=(32768, 2))
    side, sign = rng.choice([-1, 1], size=(2, len(z)))
    rows, summaries, checks = [], [], []
    for K in (8, 20, 40, 96):
        grid = Grid(K)
        if K == 20:
            write("gaussian_control.csv", gaussian_control(grid))
        # Verify endpoint saturation directly, without using the inverse oracle.
        at_bound = torch.ones((1, 1, 2), dtype=torch.float64)
        executed = steered_ddim_sample(grid.model, {}, torch.zeros_like(at_bound), 0, at_bound)
        assert abs(executed[0, 0, 1].item()-grid.suffix_e[0]) < 1e-12
        for limit in ([False, "fixed-tail", "flow"] if K == 96 else [False]):
            for arm in BUDGETS:
                levels = []
                label = limit or str(K)
                for k, a in enumerate(grid.a):
                    route, q, end, cut = oracle(grid, k, arm, limit)
                    levels.append((cut, end))
                    for mag, (p, _, _) in zip(TARGETS, end):
                        rows.append(dict(grid=label, arm=arm, k=k, t=grid.times[k],
                                         logsnr=np.log(a/(1-a)), target=mag, Q=q,
                                         route=route, endpoint=p, U=route*p))
                for idx, mag in enumerate([*TARGETS, "nominal"]):
                    indices = [0, 3] if mag == "nominal" else [idx]
                    def payoff(k):
                        cut, end = levels[k]
                        return ndtr(-cut)*np.mean([end[i][0] for i in indices])
                    def bank(k):
                        cut, end = levels[k]
                        hit = np.mean([(end[i][1] <= sign*z[:, 1]) &
                                       (sign*z[:, 1] <= end[i][2]) for i in indices], axis=0)
                        return (side*z[:, 0] > cut)*hit
                    values = np.array([payoff(j) for j in range(K)])
                    best = int(np.argmax(values))
                    d0, dl = bank(best)-bank(0), bank(best)-bank(K-1)
                    summaries.append(dict(grid=label, arm=arm, target=mag, best=best,
                        best_t=grid.times[best], U0=values[0], Ubest=values[best],
                        Ulast=values[-1], gain0=values[best]-values[0],
                        gainlast=values[best]-values[-1],
                        paired_lower0=d0.mean()-1.96*d0.std(ddof=1)/np.sqrt(len(z)),
                        paired_lowerlast=dl.mean()-1.96*dl.std(ddof=1)/np.sqrt(len(z))))
                if not limit:
                    ks = range(K) if K==20 else sorted({0, K//2, K-1})
                    worst, calls = 0., 0
                    for k in ks:
                        for mag in TARGETS:
                            worst = max(worst, sampler_check(grid, k, arm, z[:256],
                                                            side[:256], sign[:256], mag))
                            calls += 256
                    checks.append(dict(K=K, arm=arm, paths=calls, max_error=worst,
                                       predicate_mismatches=0))
        print("Verified", K, "initial endpoint maximum", .25*grid.suffix_e[0], flush=True)
    write("curves.csv", rows)
    write("optima.csv", summaries)
    write("checks.csv", checks)
    plot(rows)


def plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    def line(ax, grid, arm, mag, field, label, **style):
        sub = [r for r in rows if r["grid"]==grid and r["arm"]==arm and r["target"]==mag]
        ax.plot([r["logsnr"] for r in sub], [r[field] for r in sub], label=label, **style)
    for arm in BUDGETS:
        line(axes[0,0], "20", arm, .1, "Q", arm)
    for mag in TARGETS:
        line(axes[0,1], "20", "native", mag, "U", f"{mag:.2f}")
    for grid in ("8","20","40","96","fixed-tail","flow"):
        line(axes[1,0], grid, "native", .3, "U", grid,
             linestyle="--" if grid=="flow" else "-")
    for field in ("route","endpoint","U"):
        line(axes[1,1], "20", "native", .3, field, field)
    for ax, title in zip(axes.flat, ("Safe reversal authority (K=20)", "Native ceiling by |target| (K=20)",
                                     "Boundary target .30: refinement", "Why .30 can be reached (K=20)")):
        ax.set(title=title, xlabel="Input log-SNR (noisy → clean)", ylabel="Probability",
               ylim=(-.035,1.035))
        ax.legend(fontsize=8, ncol=2)
    fig.savefig(HERE/"pilot.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()

