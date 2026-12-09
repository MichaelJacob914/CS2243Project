import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from kernel import CFG, Predictor, model, trace
from law import Law
from timing_predictors import (PHI0, forward_derivative, identify_scale, invert_resolution,
                              jacobian, reconstructed_gain, route_resolution)


@pytest.mark.parametrize("params",CFG["models"].values())
def test_finite_forward_and_noise_derivatives(params):
    law=Law(*params)
    for a in (.13,.55,.9):
        for noise in (False,True):
            h=lambda u: .1*np.sqrt(1-u) if noise else .1
            val=lambda u: quad(lambda y:law.pdf(y,u),0,h(u))[0]
            assert val(a)==pytest.approx(law.gain(a,h(a)),abs=1e-13)
            dh=-.05/np.sqrt(1-a) if noise else 0.
            assert forward_derivative(law,a,h(a),dh)==pytest.approx((val(a+1e-5)-val(a-1e-5))/2e-5,abs=1e-9)


def test_small_radius_limit_and_global_peak():
    law=Law(.45,.25)
    c=1-law.tau2
    limit=(c-law.m2)/c**2
    assert limit==pytest.approx(8/15)
    shifts=[]
    for h in (.02,.10):
        root=brentq(lambda a:forward_derivative(law,a,h),.01,.99)
        assert law.gain(root,h)>=max(law.gain(np.linspace(0,1,1001),h))
        shifts.append((root-limit)/h**2)
        a=.4
        u,v=law.params(a)
        approximation=h*law.pdf(0,a)*(1+h*h*(u*u/v**2-1/v)/6)
        assert abs(law.gain(a,h)-approximation)<.1*h**5
    assert shifts[0]==pytest.approx(shifts[1],rel=.01)


@pytest.mark.parametrize("label",["primary","heldout"])
def test_resolution_reconstruction_without_supplied_m(label):
    law=Law(*CFG["models"][label])
    a=np.array([.03,.4,.75,.99])
    r=invert_resolution([law.features(v)["component_R"] for v in a])
    np.testing.assert_allclose(r,a*law.m2/law.params(a)[1],atol=1e-11)
    m,tau2=identify_scale(a,r)
    np.testing.assert_allclose([m*m,tau2],[law.m2,law.tau2])
    for h in (.02,.1,1.):
        np.testing.assert_allclose(reconstructed_gain(a,r,m,h),law.gain(a,h),atol=1e-12)
    # A change of physical units preserves dimensionless resolution, not fixed-h gain.
    assert np.all(reconstructed_gain(a,r,2*m,.1)<law.gain(a,.1))
    assert np.all(np.diff([route_resolution(u) for u in r])>0)


@pytest.mark.parametrize("K",[8,20])
@pytest.mark.parametrize("params",CFG["models"].values())
def test_jacobian_vs_sampler_and_inverse(K,params):
    law=Law(*params)
    mod=model(law,K)
    pred=Predictor(law,mod)
    J=jacobian(pred)
    eps=1e-5
    x=trace(mod,np.array([-eps,eps]))[:-1]
    np.testing.assert_allclose((x[:,1]-x[:,0])/(2*eps),J,rtol=1e-9)
    for k in range(K):
        for h in (eps,eps*pred.scale[k]):
            assert pred.gain(k,h)/h==pytest.approx(PHI0/J[k],rel=1e-8)
