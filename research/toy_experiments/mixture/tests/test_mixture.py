import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr
from scipy.optimize import minimize_scalar

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from law import Law
from kernel import CFG, Predictor, model, execute, trace, torch

torch.set_num_threads(1)


@pytest.mark.parametrize("params",CFG["models"].values())
def test_forward(params):
    law = Law(*params)
    rng = np.random.default_rng(143)
    b = rng.choice([-1,1],size=120000)
    x = np.sqrt(law.m2)*b + np.sqrt(law.tau2)*rng.normal(size=b.size)
    eps = rng.normal(size=b.size)
    for a in (.1,8/15,.98):
        assert abs(quad(lambda y:law.pdf(y,a),-np.inf,np.inf)[0]-1)<1e-10
        for y in (-1.5,-.05,.7):
            assert law.probability(y,a)==pytest.approx(.5*law.component(y,a,1)/law.pdf(y,a))
            score = (np.log(law.pdf(y+1e-5,a))-np.log(law.pdf(y-1e-5,a)))/2e-5
            assert law.score(y,a)==pytest.approx(score,abs=1e-8)
            assert law.clean(y,a)==pytest.approx((y+(1-a)*score)/np.sqrt(a))
            joint = lambda x: law.pdf(x,1)*np.exp(-(y-np.sqrt(a)*x)**2/(2*(1-a)))/np.sqrt(2*np.pi*(1-a))
            assert law.sign_probability(y,a)==pytest.approx(quad(joint,0,np.inf)[0]/law.pdf(y,a))
        y = np.sqrt(a)*x+np.sqrt(1-a)*eps
        for h in CFG["radii"]:
            g = law.gain(a,h)
            assert g==pytest.approx(quad(lambda y:law.pdf(y,a),-h,0)[0])
            assert abs(np.mean((y<0)&(y>-h))-g)<5*np.sqrt(g*(1-g)/len(y))


def test_optimum_and_null():
    law = Law(*CFG["models"]["primary"])
    best = minimize_scalar(lambda a:-law.pdf(0,a),bounds=(0,1),method="bounded")
    assert best.x==pytest.approx(8/15,abs=2e-6)
    assert law.params(best.x)[0]**2 < law.params(best.x)[1]
    for a in (.2,.6,.999):
        r=a*.7/(1-a+a*.7)
        assert Law(0,.7).features(a)["sign_R"]==pytest.approx(2*np.arcsin(r)/np.pi)


@pytest.mark.parametrize("K",[8,20])
@pytest.mark.parametrize("clip",[False,"clean","all"])
def test_kernel(K,clip):
    law=Law(*CFG["models"]["primary"])
    mod=model(law,K,clip)
    pred=Predictor(law,mod)
    z=np.linspace(-7,7,2049)
    path=trace(mod,z)
    assert np.array_equal(mod.ddim_t.numpy(),np.arange(K-1,-1,-1)*(100//K))
    assert np.all(np.diff(path,axis=1)>=-1e-12)
    assert np.array_equal(path>0,np.broadcast_to(z>0,path.shape))
    for k in range(K):
        assert np.allclose(path[k],pred.transport(z,0,k))
        assert np.array_equal(execute(mod,z,k,0),path[-1])
        assert not np.array_equal(execute(mod,z,k,0,False),path[-1])
        h=.1
        final=execute(mod,z,k,h/pred.scale[k])
        assert np.allclose(final,trace(mod,z,k,h)[-1])
        assert np.array_equal(final>0,z>pred.threshold(k,h))


@pytest.mark.parametrize("K",[8,20])
def test_gaussian_finite_multiplier(K):
    law=Law(*CFG["models"]["null"])
    mod=model(law,K)
    pred=Predictor(law,mod)
    L=law.tau2
    a,b=pred.a,pred.b
    # Covariance regression multiplier for each deterministic Gaussian transition.
    mult=(np.sqrt(a*b)*L + np.sqrt((1-a)*(1-b)))/(1-a+a*L)
    scale=np.r_[1,np.cumprod(mult)]
    z=np.array([-.79,.41])
    assert np.allclose(trace(mod,z),scale[:,None]*z,atol=1e-12)
    for k in range(K):
        assert pred.gain(k,.1)==pytest.approx(ndtr(.1/scale[k])-.5)
    assert abs(scale[-1]-np.sqrt(L))>.001


