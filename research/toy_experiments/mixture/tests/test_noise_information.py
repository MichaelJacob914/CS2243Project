import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from adaptive import predictor, success
from kernel import execute
from noise_information import interval_values


@pytest.mark.parametrize("capped", [False,True])
def test_joint_information_against_repository_trajectories(capped):
    preds=[predictor(s) for s in ("primary","heldout")]
    steps=np.arange(20)
    if capped:
        steps=steps[.1 <= preds[0].scale]
    late=steps[-1]
    r=np.array([-success(p,"physical",.1)[0][steps] for p in preds])
    cutoff=r[0].max()
    assert steps[r[0].argmax()]==11 and steps[r[1].argmax()]==late
    # Include the thin interval lost by rounding the decision threshold down.
    edges=np.unique(np.r_[0,.109205,r.ravel(),np.inf])
    x=(edges[:-1]+edges[1:])/2
    x[-1]=edges[-2]+1
    mass=np.diff(ndtr(edges))
    actual=[]
    for c,p in enumerate(preds):
        hits=np.stack([execute(p.mod,-x,k,.1/p.scale[k])>0 for k in steps])
        np.testing.assert_array_equal(hits,x < r[c,:,None])
        selected=np.where(x<=cutoff,hits[11],hits[-1])
        np.testing.assert_array_equal(selected,hits.any(axis=0))
        if c==0:
            assert np.any(selected & ~np.where(x<=.109205,hits[11],hits[-1]))
        actual.append(hits)
    # Integrate executed binary outcomes: average before or after optimizing
    # according to which information is available at the decision.
    hits=np.array(actual,dtype=float)
    for q in [.5,.61,.75,.9,1.]:
        values=interval_values(r,q)
        cue_hits=np.stack([q*hits[0]+(1-q)*hits[1],(1-q)*hits[0]+q*hits[1]])
        assert values["neither"]==pytest.approx((hits.mean(axis=0)@mass).max())
        assert values["cue_only"]==pytest.approx((cue_hits@mass).max(axis=1).mean())
        assert values["z_and_cue"]==pytest.approx(cue_hits.max(axis=1).mean(axis=0)@mass)
        assert values["z_only"]==pytest.approx(hits.mean(axis=0).max(axis=0)@mass)
        assert values["z_only"]==pytest.approx(values["true_context"])
        assert values["z_and_cue"]==pytest.approx(values["z_only"])


def test_disjoint_winners_make_context_valuable_after_noise():
    p=predictor("primary")
    high,low=-success(p,"physical",.1)[0][[11,19]]
    radii=np.array([[high,low],[low,high]])
    for q in [.5,.75,1.]:
        v=interval_values(radii,q)
        assert v["z_and_cue"]-v["z_only"]==pytest.approx((q-.5)*(ndtr(high)-ndtr(low)))
