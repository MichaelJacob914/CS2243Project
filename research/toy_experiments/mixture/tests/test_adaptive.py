import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import roots_legendre

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from adaptive import costs, cost_statistics, cue_policy, first_profitable_accuracy, predictor, success
from kernel import CFG, execute, trace


@pytest.mark.parametrize("units", ["physical","noise"])
@pytest.mark.parametrize("radius", CFG["radii"])
def test_inverse_intervals_against_full_sampler(units,radius):
    p = predictor("primary")
    cuts,gains = success(p,units,radius)
    edges = np.unique(np.r_[-5,cuts,0,5])
    z = (edges[1:]+edges[:-1])/2
    base = trace(p.mod,z)[-1]
    rescued = []
    for k in range(len(cuts)):
        w = radius/p.scale[k] if units=="physical" else radius
        hit = (base<0) & (execute(p.mod,z,k,w)>0)
        np.testing.assert_array_equal(hit,(z>cuts[k]) & (z<0))
        rescued.append(hit)
    np.testing.assert_array_equal(np.any(rescued,axis=0),rescued[gains.argmax()])


@pytest.mark.parametrize("units",["physical","noise"])
def test_independent_cost_quadrature(units):
    p = predictor("primary")
    # Different rule, direct repository prefix trajectories rather than NumPy transport.
    nodes,weights = roots_legendre(2048)
    x = 5*(nodes+1)
    required = -trace(p.mod,-x)[:-1]
    if units=="noise":
        required /= p.scale[:,None]
    mass = 5*weights*np.sqrt(2/np.pi)*np.exp(-x*x/2)
    best, totals, bins = cost_statistics(p,units)
    np.testing.assert_allclose(totals[:-1], required@mass,atol=1e-10)
    assert totals[-1]==pytest.approx(required.min(axis=0)@mass,abs=2e-7)
    assert sum(b["weighted_saving"] for b in bins)==pytest.approx(totals[best]-totals[-1])
    if units=="noise":
        assert best==0
        assert totals[-1]==pytest.approx(np.sqrt(2/np.pi))


def test_cue_bounds_and_threshold():
    table=np.array([success(predictor(name),"physical",.1)[1] for name in ("primary","heldout")])
    fixed=table.mean(axis=0).max()
    oracle=table.max(axis=1).mean()
    threshold=first_profitable_accuracy(table)
    for q in [.5,threshold-1e-4,threshold+1e-4,.75,1.]:
        _,value=cue_policy(table,q)
        # Enumerate all 400 step-pair policies under the joint context/cue law.
        brute=max(.5*(q*(table[0,i]+table[1,j])+(1-q)*(table[0,j]+table[1,i]))
                  for i,j in itertools.product(range(20),repeat=2))
        assert value==pytest.approx(brute,abs=1e-14)
        assert fixed-1e-14<=value<=oracle+1e-14
        assert (value>fixed+1e-14)==(q>threshold)
        assert cue_policy(table[[0,0]],q)[1]==pytest.approx(table[0].max())
    assert cue_policy(table,1)[1]==pytest.approx(oracle)
