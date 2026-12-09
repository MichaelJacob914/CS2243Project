"""Native oracle sensitivity: product of one-dimensional monotone interval measures."""
import sys
import numpy as np
from scipy.special import ndtri, logit
from oracle import HERE, p, save

sys.path.insert(0, str(HERE.parent / "experiment_a"))
import run as a

Q = 8192
RANKS = (np.arange(Q) + .5) / Q
Z = ndtri(RANKS)


def initial(alpha, rho, law):
    return a.ppf(RANKS, alpha, rho) if law == "forward" and rho else Z


def endpoint_limits(levels, k, origin, h, rho, clipped, flow):
    lo, hi = origin-h, origin+h
    if flow:
        if rho:
            return tuple(.25*a.ppf(a.cdf(y, levels[k], rho), 1., rho) for y in (lo, hi))
        return .25*lo, .25*hi
    if not clipped and not rho:
        b = np.r_[levels[k+1:], 1.]
        J = np.prod(np.sqrt(levels[k:]*b) + np.sqrt((1-levels[k:])*(1-b)))
        return .25*J*lo, .25*J*hi
    return tuple(.25*a.suffix(x, levels, k, rho, clipped) for x in (lo, hi))


def scenario(K, schedule, model, clipped, flow, law, rows):
    levels = a.levels(K, schedule)
    rr, er = {"route75":(.75,0.), "route90":(.90,0.), "gaussian":(0.,0.),
              "endpoint75":(0.,.75)}[model]
    zr, ze = (initial(levels[0], rho, law) for rho in (rr, er))
    rb = a.bank(levels, rr, zr, clipped, flow)
    eb = a.bank(levels, er, ze, clipped, flow)
    for k, ((ur,cr,t),(ue,ce,_)) in enumerate(zip(rb,eb)):
        s = np.sqrt(1-levels[k]) if k else 1.
        for arm, r, e, h in (("native",cr,ce,s), ("kick",ur,ue,s),
                             ("physical25",ur,ue,.25), ("physical50",ur,ue,.50)):
            route = np.mean(r+h>t)
            lo, hi = endpoint_limits(levels,k,e,h,er,clipped,flow)
            for g in p.TARGETS:
                # Closed physical aperture, including saturated singleton .25 for g=.30.
                end = np.mean((lo<=g+p.TOL+1e-14) & (hi>=g-p.TOL-1e-14))
                rows.append(dict(K=K,schedule=schedule,model=model,clipped=clipped,flow=flow,
                                 init=law,arm=arm,k=k,alpha=levels[k],logsnr=logit(levels[k]),
                                 mag=g,route=route,endpoint=end,joint=route*end))


def main():
    rows=[]
    for K in (8,20,40,96):
        for sch in ("cosine","logsnr"):
            for law in ("normal","forward"):
                scenario(K,sch,"route75",False,False,law,rows)
    for K in (8,20):
        scenario(K,"native","route75",False,False,"normal",rows)
    for law in ("normal","forward"):
        scenario(96,"cosine","route75",False,True,law,rows)
    for m in ("gaussian","route90","endpoint75"):
        scenario(20,"cosine",m,False,False,"normal",rows)
    scenario(20,"cosine","route75",True,False,"normal",rows)
    save("sensitivity.csv",rows)
    # Check against independent root-integrated primary formula.
    import csv
    with (HERE/"curves.csv").open() as f:
        orig={(int(row["k"]),row["arm"],float(row["mag"])):float(row["joint_exact"])
              for row in csv.DictReader(f) if row["d"]=="0.25" and
              row["arm"] in ("native","kick","physical25","physical50")}
    nominal=[r for r in rows if (r["K"],r["model"],r["init"],r["schedule"],r["clipped"],r["flow"])
             == (20,"route75","normal","cosine",False,False)]
    err=max(abs(r["joint"]-orig[r["k"],r["arm"],r["mag"]]) for r in nominal)
    assert err<2/Q,err
    print("nominal maximum probability error:",err)


if __name__=="__main__":
    main()
