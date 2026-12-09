"""Value of information for one positive intervention on the unclipped 20-step grid."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri, roots_legendre

from kernel import CFG, Predictor, model
from law import Law
from study import save


def predictor(label):
    law = Law(*CFG["models"][label])
    return Predictor(law, model(law, 20))


def costs(pred, magnitude, units):
    """Cost infima for a negative baseline of magnitude |initial noise|."""
    state = np.asarray(magnitude)
    values = []
    for k, scale in enumerate(pred.scale):
        values.append(state if units == "physical" else state / scale)
        state = pred.transport(state, k, k + 1)
    return np.stack(values)


def success(pred, units, radius):
    h = np.full_like(pred.a, radius) if units == "physical" else radius * pred.scale
    cuts = np.array([pred.threshold(k, value) for k, value in enumerate(h)])
    return cuts, .5 - ndtr(cuts)


def cost_statistics(pred, units):
    # Split at both quantile-bin edges and changes of the lower envelope.
    edges = np.array([0, ndtri(.55), ndtri(.75), ndtri(.95), 10.])
    grid = np.linspace(1e-8, edges[-1], 10001)
    winner = costs(pred, grid, units).argmin(axis=0)
    breaks = []
    for i in np.flatnonzero(np.diff(winner)):
        left, right = winner[i:i+2]
        def difference(x):
            vals = costs(pred, x, units)
            return vals[left] - vals[right]
        breaks.append(brentq(difference, grid[i], grid[i+1]))
    knots = np.unique(np.r_[edges, breaks])
    nodes, weights = roots_legendre(48)
    means = np.zeros((4, len(pred.a)+1))
    for lo, hi in zip(knots[:-1], knots[1:]):
        x = lo + (hi-lo)*(nodes+1)/2
        vals = costs(pred, x, units)
        vals = np.vstack([vals, vals.min(axis=0)])
        mass = (hi-lo)/2 * weights * np.sqrt(2/np.pi)*np.exp(-x*x/2)
        means[np.searchsorted(edges[1:], (lo+hi)/2)] += np.sum(vals * mass, axis=1)
    total = means.sum(axis=0)
    best = int(total[:-1].argmin())
    bins = []
    for i,(ql,qh) in enumerate(zip([0,.1,.5,.9],[.1,.5,.9,1])):
        saved = means[i,best]-means[i,-1]
        bins.append(dict(units=units,q_lo=ql,q_hi=qh,fixed_mean=means[i,best]/(qh-ql),
                         adaptive_mean=means[i,-1]/(qh-ql),weighted_saving=saved))
    return best,total,bins


def cue_policy(payoffs, accuracy):
    """Equiprobable contexts; binary symmetric cue, independent of noise given context."""
    posterior = np.array([[accuracy,1-accuracy],[1-accuracy,accuracy]])
    conditional = posterior @ payoffs
    return conditional.argmax(axis=1), conditional.max(axis=1).mean()


def first_profitable_accuracy(payoffs):
    # Each cue's conditional payoff is affine in accuracy. Find the first
    # challenger that overtakes the globally best step on either branch.
    fixed = payoffs.mean(axis=0).argmax()
    intercept = payoffs.mean(axis=0)
    slope = payoffs[0]-payoffs[1]
    slope_gap = np.abs(slope-slope[fixed])
    mask = slope_gap > 0
    crossings = .5 + (intercept[fixed]-intercept[mask])/slope_gap[mask]
    return min((q for q in crossings if q<1),default=np.nan)


def main():
    primary = predictor("primary")
    binary, individual, bins = [], [], []
    for units in ("physical","noise"):
        for radius in CFG["radii"]:
            cuts, gains = success(primary, units, radius)
            union = .5-ndtr(cuts.min())
            for k,gain in enumerate(gains):
                binary.append(dict(units=units,radius=radius,k=k,initial_cut=cuts[k],
                                   gain=gain,best_fixed=gains.max(),oracle=union,regret=union-gain))
        best, totals, quantiles = cost_statistics(primary,units)
        bins.extend(quantiles)
        for k,value in enumerate(totals[:-1]):
            individual.append(dict(units=units,k=k,mean_cost=value,best_k=best,
                                   adaptive_cost=totals[-1],regret=value-totals[-1]))
    save("adaptive_binary",binary)
    save("adaptive_cost",individual)
    save("adaptive_cost_bins",bins)

    payoffs = np.array([success(predictor(label),"physical",.1)[1]
                        for label in ("primary","heldout")])
    context = []
    for label,table in [("physical",payoffs),("identical",payoffs[[0,0]]),
                        ("physical_feasible_only",payoffs[:,.1 <= primary.scale*CFG["max_noise_kick"]])]:
        fixed = table.mean(axis=0)
        oracle = table.max(axis=1).mean()
        threshold = first_profitable_accuracy(table)
        qs = np.linspace(.5,1,101)
        if np.isfinite(threshold):
            qs = np.unique(np.r_[qs,threshold])
        for q in qs:
            steps,value = cue_policy(table,q)
            context.append(dict(setting=label,accuracy=q,k_fixed=fixed.argmax(),
                                k_cue_primary=steps[0],k_cue_heldout=steps[1],
                                fixed_gain=fixed.max(),cue_gain=value,oracle_gain=oracle,
                                headroom=value-fixed.max(),regret=oracle-value,
                                threshold=threshold))
    save("adaptive_context",context)


if __name__ == "__main__":
    main()
