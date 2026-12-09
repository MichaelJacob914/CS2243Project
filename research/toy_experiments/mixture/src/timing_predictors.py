"""Frozen timing rules, evaluated on the existing unclipped finite DDIM grids."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import ndtr
import torch

from compare import read
from kernel import CFG, Predictor, W, execute, model, trace
from law import Law
from study import save

STRESS_RADIUS = 1.
PHI0 = 1/np.sqrt(2*np.pi)


def forward_derivative(law,a,h,dh=0.):
    u,v = law.params(a)
    c = 1-law.tau2
    terms = [(c*(h+sign*u)+sign*v*u/a)*np.exp(-(h+sign*u)**2/(2*v))
             for sign in (-1,1)]
    return PHI0*sum(terms)/(4*v**1.5) + law.pdf(h,a)*dh


def route_resolution(rho):
    # Symmetry permits conditioning on B=+1. Integrate in independent noise units.
    return quad(lambda z:PHI0*np.exp(-z*z/2)*np.tanh(rho+np.sqrt(rho)*z)**2,
                -12,12,epsabs=1e-13)[0]


def invert_resolution(values):
    def inverse(r):
        if not 0 <= r < 1:
            raise ValueError('Expected finite-SNR population route resolution in [0,1).')
        upper = 1.
        while route_resolution(upper)<r:
            upper *= 2
        return brentq(lambda rho:route_resolution(rho)-r,0,upper,xtol=1e-14)
    return np.array([inverse(r) for r in values])


def identify_scale(a,rho):
    # In calibrated VP units a/rho is affine in a; its intercept is 1/m^2.
    intercept,slope = np.polynomial.polynomial.polyfit(a,a/rho,1)
    return 1/np.sqrt(intercept), 1+slope/intercept


def reconstructed_gain(a,rho,m,h):
    radius = h*np.sqrt(rho/a)/m
    return (ndtr(radius-np.sqrt(rho))+ndtr(radius+np.sqrt(rho))-1)/2


def jacobian(pred):
    a,b = pred.a,pred.b
    law = pred.law
    _,v = law.params(a)
    A = np.sqrt((1-b)/(1-a))
    C = np.sqrt(b)-np.sqrt(a)*A
    clean_slope = np.sqrt(a)*(law.tau2/v + (1-a)*law.m2/v**2)
    return np.r_[1.,np.cumprod(A+C*clean_slope)[:-1]]


def density_at_zero(prefix):
    # Gaussian KDE with fixed normal-reference bandwidth, no reward labels.
    bw = 1.06*prefix.std(axis=1,ddof=1)*prefix.shape[1]**(-.2)
    return PHI0*np.exp(-.5*(prefix/bw[:,None])**2).mean(axis=1)/bw


def run_case(label,K,diagnostics,windows,cal,eval_z):
    law=Law(*CFG["models"][label])
    mod=model(law,K)
    pred=Predictor(law,mod)
    a=pred.a
    kgrid=np.arange(K)
    ls=np.log(a/(1-a))
    diag=[r for r in diagnostics if r["model"]==label and r["K"]==K]
    resolved=np.array([r["finite_R"] for r in diag])
    window=W.curve_stats(ls,resolved)
    plan=1-np.array([r["plan"] for r in diag])
    open_mid=W.curve_stats(kgrid,plan)["mid"]
    frozen={
        "DDPM midpoint":-abs(ls-window["mid"]),
        "DDPM window onset":-abs(ls-window["lo"]),
        "Exp15 plan margin":-abs(kgrid-max(0,np.floor(open_mid)-1))}
    def width(name):
        return next(r for r in windows if r["model"]==name and r["K"]==K and r["feature"]=="finite_R")
    pol=width(label)
    null=width("null_repeat" if label=="null" and K==20 else "null")
    gate="no independent repeat" if label=="null" and K==8 else (
        "narrower" if pol["width_complete"]>=.95 and null["width_complete"]>=.95
        and pol["width_hi"]<null["width_lo"] else "not separated")
    density=density_at_zero(trace(mod,cal)[:-1])
    J=jacobian(pred)
    route=np.array([r["component_R"] for r in diag])
    if law.m2:
        rho=invert_resolution(route)
        m,tau2=identify_scale(a,rho)
        np.testing.assert_allclose([m*m,tau2],[law.m2,law.tau2],atol=1e-9)
    rows,curves=[],[]
    for units in ("physical","noise"):
        for radius in [*CFG["radii"],STRESS_RADIUS]:
            h=radius*(np.ones(K) if units=="physical" else pred.scale)
            w=h/pred.scale
            exact=np.array([pred.gain(k,h[k]) for k in kgrid])
            forward=law.gain(a,h)
            full=reconstructed_gain(a,rho,m,h) if law.m2 else np.full(K,np.nan)
            if law.m2:
                np.testing.assert_allclose(full,forward,atol=1e-11,rtol=0)
            empirical=[]
            for k in kgrid:
                rescued=(eval_z<0)&(execute(mod,eval_z,k,w[k])>0)
                np.testing.assert_array_equal(rescued,(eval_z<0)&(eval_z>pred.threshold(k,h[k])))
                empirical.append(rescued.mean())
                curves.append(dict(model=label,K=K,k=k,t=int(mod.ddim_t[k]),alpha=a[k],logsnr=ls[k],
                                   units=units,radius=radius,h=h[k],required_w=w[k],feasible=w[k]<=1,
                                   route_R=route[k],sign_R=diag[k]["sign_R"],finite_R=resolved[k],
                                   prefix_density_kde=density[k],J=J[k],forward=forward[k],route_forward=full[k],
                                   kde_gain=h[k]*density[k],jac_gain=PHI0*h[k]/J[k],exact=exact[k]))
            scores={**frozen,"Route reconstruction":full,"Prefix KDE":h*density,
                    "Local Jacobian":PHI0*h/J,"DDIM inverse":exact}
            for capped in (False,True):
                allowed=kgrid[w<=CFG["max_noise_kick"]] if capped else kgrid
                best=allowed[exact[allowed].argmax()]
                for name,score in scores.items():
                    defined=np.all(np.isfinite(score))
                    k=allowed[score[allowed].argmax()] if defined else None
                    row=dict(model=label,K=K,units=units,radius=radius,unit_cap=capped,method=name,
                             status="ok" if defined else "no route label" if not law.m2 and name=="Route reconstruction" else "censored",
                             width_gate=gate,k_oracle=best,oracle_gain=exact[best],excluded=K-len(allowed))
                    fields=dict.fromkeys(["k","t","alpha","logsnr","required_w","within_unit_cap",
                                          "actual_gain","regret","eval_gain","paired_regret_se"],np.nan)
                    if defined:
                        regret=exact[best]-exact[k]
                        fields.update(k=k,t=int(mod.ddim_t[k]),alpha=a[k],logsnr=ls[k],required_w=w[k],
                                      within_unit_cap=w[k]<=1,actual_gain=exact[k],regret=regret,
                                      eval_gain=empirical[k],paired_regret_se=np.sqrt(regret*(1-regret)/len(eval_z)))
                    rows.append(row|fields)
    return rows,curves


def main():
    torch.set_num_threads(1)
    diagnostics,windows=read("diagnostics"),read("windows")
    seeds=CFG["seeds"]
    cal=np.random.default_rng(seeds["calibration"]).normal(size=CFG["calibration_size"])
    eval_z=np.random.default_rng(seeds["evaluation"]).normal(size=CFG["evaluation_size"])
    rows,curves=[],[]
    for label in CFG["models"]:
        for K in CFG["steps"]:
            r,c=run_case(label,K,diagnostics,windows,cal,eval_z)
            rows.extend(r)
            curves.extend(c)
    save("timing_predictors",rows)
    save("timing_curves",curves)


if __name__=="__main__":
    main()
