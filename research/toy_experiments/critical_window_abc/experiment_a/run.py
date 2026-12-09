"""Experiment A: reward-blind safe/sign reversal, deterministic scalar DDIM."""
from pathlib import Path
import csv
import sys
import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit, ndtr, ndtri

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "trajectory_pilot"))
import pilot
import torch

N = 4096
SEED = 2243001
RSTAR = pilot.R_MIN
DKW = np.sqrt(np.log(40) / (2*N))
S = np.arange(9)/8
TENT = .8*(1-abs(2*S-1))
LAND = .25*np.maximum(0, 4*S-3)
OUT = HERE / "results"


def write(name, rows):
    with (OUT/name).open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def posterior(x, a, rho):
    v = 1-a*rho
    m = np.sqrt(rho)
    return (np.sqrt(a)*(1-rho)*x+(1-a)*m*np.tanh(np.sqrt(a)*m*x/v))/v


def sign_agreement(x, a, rho):
    """P(executable clean sign agrees in two independent exact posterior draws)."""
    v = 1-a*rho
    wt = expit(2*np.sqrt(a*rho)*x/v)
    lin = np.sqrt(a)*(1-rho)*x/v
    off = np.sqrt(rho)*(1-a)/v
    sd = np.sqrt((1-rho)*(1-a)/v)
    p = wt*ndtr((lin+off)/sd)+(1-wt)*ndtr((lin-off)/sd)
    return (p*p+(1-p)**2).mean()


def cdf(x, a, rho):
    m, sd = np.sqrt(a*rho), np.sqrt(1-a*rho)
    return (ndtr((x-m)/sd)+ndtr((x+m)/sd))/2


def ppf(p, a, rho):
    # Use symmetry so both tails retain precision. Sub-grid accuracy tested in checks.
    x = np.linspace(-12, 0, 65537)
    q = np.minimum(p, 1-p)
    return np.where(p < .5, 1, -1)*np.interp(q, cdf(x, a, rho), x)


def one(x, a, b, rho, clip):
    m = posterior(x, a, rho)
    if clip:
        m = np.clip(m, -1, 1)
    e = (x-np.sqrt(a)*m)/np.sqrt(1-a)
    if clip:
        e = np.clip(e, -2, 2)
    return np.sqrt(b)*m+np.sqrt(1-b)*e, np.sqrt(b)*m


def levels(K, schedule):
    grid = pilot.Grid(K)
    if schedule == "logsnr":
        return expit(np.linspace(logit(grid.a[0]), logit(grid.a[-1]), K))
    if schedule == "native":
        return grid.model.alphas_cumprod[np.arange(K-1, -1, -1)*(100//K)].numpy()
    return grid.a


def bank(a, rho, z, clip, flow):
    """Input thresholds by backward scalar inversion, all prefix states forward."""
    b = np.r_[a[1:], 1.]
    threshold = np.empty_like(a)
    t = RSTAR
    for k in reversed(range(len(a))):
        if flow:
            t = float(ppf(cdf(RSTAR, 1., rho), a[k], rho))
        else:
            t = brentq(lambda x: one(x, a[k], b[k], rho, clip)[0]-t, 0, 12)
        threshold[k] = t
    u = z.copy()
    center = np.zeros_like(z)
    rank = cdf(z, a[0], rho)
    for k, (ak, bk) in enumerate(zip(a, b)):
        if flow and k:
            u = ppf(rank, ak, rho)
            center = np.sqrt(ak)*posterior(u, ak, rho)
        yield u, center, threshold[k]
        u, center = one(u, ak, bk, rho, clip)


def suffix(x, a, k, rho, clip=False):
    for j in range(k, len(a)):
        x, _ = one(x, a[j], a[j+1] if j+1<len(a) else 1., rho, clip)
    return x


def crossing(values, threshold):
    above = np.where(np.array(values) > threshold)[0]
    return (above[-1]+1 if len(above) else 0)


def bracket(k, x):
    return (x[k-1] if k else np.nan, x[k] if k<len(x) else np.nan)


def window(rows):
    x = np.array([row["logsnr"] for row in rows])
    q = np.array([row["Q_integral"] for row in rows])
    mc = np.array([row["Q_mc"] for row in rows])
    on, end = (crossing(q, q0) for q0 in (.75,.25))
    ol, oh = bracket(on, x)
    el, eh = bracket(end, x)
    # Threshold was possibly crossed before observation if already low at first sample.
    width = eh-oh if 0<on<=end<len(x) else np.nan
    return dict(onset_k=on if on<len(x) else None, end_k=end if end<len(x) else None,
                onset_lower=ol, onset_upper=oh, end_lower=el, end_upper=eh,
                width=width, width_lower=max(0.,el-oh) if np.isfinite(width) else np.nan, width_upper=eh-ol if np.isfinite(width) else np.nan, span=x[-1]-x[0],
                localized=bool(0<on<=end<len(x) and width <= (x[-1]-x[0])/3),
                onset_censor="left" if on==0 else "right" if on==len(x) else "none",
                end_censor="left" if end==0 else "right" if end==len(x) else "none",
                localization_grid_ambiguous=bool(np.isfinite(width) and el-oh <= (x[-1]-x[0])/3 < eh-ol),
                onset_mc_earliest=crossing(np.maximum(0,mc-DKW),.75),
                onset_mc_latest=crossing(np.minimum(1,mc+DKW),.75),
                end_mc_earliest=crossing(np.maximum(0,mc-DKW),.25),
                end_mc_latest=crossing(np.minimum(1,mc+DKW),.25),
                late_recoveries_over_75=int(np.sum((q[:-1]<=.75)&(q[1:]>.75))),
                late_recoveries_over_25=int(np.sum((q[:-1]<=.25)&(q[1:]>.25))))


def run(model, K, schedule, clip, flow, init, raw, seeds, draws):
    rho = dict(route75=.75, route90=.90, gaussian=0., endpoint75=0.)[model]
    a = levels(K, schedule)
    # Half-normal midpoint quadrature: Q is one lower interval in |seed|;
    # deterministic probability integration error at most 1/(2N).
    ranks = (np.arange(N)+.5)/N
    quad = ndtri((1+ranks)/2)
    z = seeds[:,0]
    if init == "forward":
        z = ppf(ndtr(z), a[0], rho)
        quad = ppf(ndtr(quad), a[0], rho)
    joint = np.r_[z,quad]
    forward = seeds[:,2]*np.sqrt(1-a[:,None]*rho)+np.sqrt(a[:,None]*rho)*np.sign(seeds[:,3])
    rows, cdfs, diag = [], [], []
    full = K==20 and schedule=="cosine" and not clip and not flow and init=="normal"
    physical = full and model=="route75"
    meta = dict(model=model,K=K,schedule=schedule,clip=clip,flow=flow,init=init)
    if physical:
        end_states = list(bank(a, 0., seeds[:,1], False, False))
        base_r, base_e = suffix(z,a,0,rho),suffix(seeds[:,1],a,0,0.)
    for k,(u,c,t) in enumerate(bank(a,rho,joint,clip,flow)):
        s = np.sqrt(1-a[k]) if k else 1.
        inf = dict(**meta,k=k,alpha=a[k],logsnr=logit(a[k]))
        arms = [("native",c,s,1.)]
        if full:
            arms = [(name,v,scale,w) for name,v,scale in
                    [("native",c,s),("kick",u,s),("physical",u,1.)]
                    for w in ((.25,.5) if name=="physical" else (.5,1.,2.))]
        for name,v,scale,w in arms:
            for event, boundary in [("sign",0.),("safe",t)]:
                radii = (boundary+abs(v))/scale
                q_mc = (radii[:N]<w).mean()
                q = (radii[N:]<w).mean()
                rec = dict(**inf,actuator=name,budget=w,event=event,Q_integral=q,Q_mc=q_mc)
                rows.append(rec)
                if not full:
                    continue
                rand = np.sign(z[:,None])*(v[:N,None]+scale*w*draws)<-boundary
                prob = np.clip((1-radii[:N]/w)/2,0,1)
                rec.update(random_rate=rand.mean(),random_analytic=prob.mean(),
                           random_prefix_se=rand.mean(1).std(ddof=1)/np.sqrt(N))
                for p,val in zip((10,50,90),np.percentile(radii[:N],[10,50,90])):
                    rec[f"radius_p{p}"]=val
                if physical and (w==1 or (name=="physical" and w==.5)):
                    # At the infimal command radius the route is on the boundary.
                    # Among eligible endpoints choose the one nearest base (monotone suffix).
                    ue, ce, _ = end_states[k]
                    ve = ce if name=="native" else ue
                    radius = radii[:N]*scale
                    ye = np.clip(ue,ve-radius,ve+radius)
                    dr = -np.sign(z)* (RSTAR if event=="safe" else 0.) - base_r
                    de = suffix(ye,a,k,0.)-base_e
                    rms = np.sqrt(np.mean((dr[:,None]*TENT+de[:,None]*LAND)**2,axis=1))
                    for p,val in zip((10,50,90),np.percentile(rms,[10,50,90])):
                        rec[f"vertex_rms_p{p}"]=val
                    rec["input_displacement_median"]=np.median(np.maximum(abs(-np.sign(z)*boundary-u[:N]),abs(ye-ue)))
                    tail = np.geomspace(4., max(4., 1.001*radii[:N].max()), 32)
                    for budget in np.unique(np.r_[np.linspace(0,4,81), tail]):
                        cdfs.append(dict(k=k,actuator=name,event=event,budget=budget,
                                         Q=(radii[:N]<budget).mean()))
                if physical and name!="physical":
                    for H in (.25,.5):
                        # Intersect input-space boxes in both coordinates; the
                        # endpoint is unrestricted but its feasible interval cannot be empty.
                        ue, ce, _ = end_states[k]
                        ecenter = ce if name=="native" else ue
                        feasible = (abs(ecenter-ue)<=scale*w+H) & (abs(v[:N]-u[:N])<=scale*w+H)
                        rec[f"Q_intersection_H{int(H*100)}"]=np.mean(feasible & (radii[:N]<w) & ((boundary+abs(u[:N]))<H))
        if full:
            diag.append(dict(**inf,posterior_actual=sign_agreement(u[:N],a[k],rho),
                             posterior_forward=sign_agreement(forward[k],a[k],rho)))
    raw.extend(rows)
    return cdfs,diag


def plots(rows, summary):
    def pick(model="route75", K=20, schedule="cosine", actuator="native",budget=1.,event="safe"):
        return [r for r in rows if (r["model"],r["K"],r["schedule"],r["actuator"],r["budget"],r["event"])==
                (model,K,schedule,actuator,budget,event) and not r["clip"] and not r["flow"] and r["init"]=="normal"]
    fig,axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
    def line(ax, data, y, label,style="-"):
        ax.plot([r["logsnr"] for r in data],[r[y] for r in data],style,label=label)
    for model in ("route75","route90","gaussian","endpoint75"):
        line(axs[0,0],pick(model=model),"Q_integral",model,"--" if model=="endpoint75" else "-")
    for arm,w in [("native",1.),("kick",1.),("physical",.25),("physical",.5)]:
        line(axs[0,1],pick(actuator=arm,budget=w),"Q_integral",f"{arm} {w}")
    for event in ("sign","safe"):
        for p in (10,50,90):
            line(axs[1,0],pick(event=event),f"radius_p{p}",f"{event} p{p}",":" if event=="sign" else "-")
    axs[1,0].set_yscale("symlog",linthresh=.1)
    for K in (8,20,40,96):
        line(axs[1,1],pick(K=K),"Q_integral",f"K={K}")
    for ax,title in zip(axs.flat,["Safe reversal: distribution","Safe reversal: actuator","Minimum native command radius","Safe reversal: grid refinement"]):
        ax.set(title=title,xlabel="Input log-SNR (noisy → clean)")
        ax.set_ylabel("Probability" if ax!=axs[1,0] else "Command radius")
        ax.legend(fontsize=8)
    fig.savefig(OUT/"critical-window.png",dpi=170)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    seeds,draws = rng.normal(size=(N,4)),rng.uniform(-1,1,(N,32))
    # Keep the actual random inputs, not just the seed: the individual-prefix
    # estimates can then be reproduced without relying on a future RNG version.
    np.savez_compressed(OUT/"diagnostic_bank.npz", seeds=seeds, uniform_commands=draws)
    rows,cdfs,diag=[],[],[]
    scenarios=[(m,20,"cosine",False,False,"normal") for m in ("route75","route90","gaussian","endpoint75")]
    scenarios += [("route75",k,s,False,False,"normal") for k in (8,20,40,96)
                  for s in ("cosine","logsnr") if (k,s)!=(20,"cosine")]
    scenarios += [("route75",8,"native",False,False,"normal"),
                  ("route75",20,"cosine",True,False,"normal")]
    scenarios += [("route75",96,"cosine",False,f,i) for f,i in
                  ((True,"normal"),(True,"forward"),(False,"forward"))]
    for scenario in scenarios:
        c,d=run(*scenario,rows,seeds,draws)
        cdfs.extend(c)
        diag.extend(d)
    # Fill optional metrics explicitly, not with numerical zeros.
    keys=list(dict.fromkeys(key for row in rows for key in row))
    write("curves.csv",[{k:r.get(k) for k in keys} for r in rows])
    write("radius_cdf.csv",cdfs)
    write("posterior.csv",diag)
    groupkeys=["model","K","schedule","clip","flow","init","actuator","budget","event"]
    from itertools import groupby
    def key(row):
        return tuple(row[k] for k in groupkeys)
    summary=[dict(zip(groupkeys,k),**window(list(g))) for k,g in groupby(sorted(rows,key=key),key)]
    write("windows.csv",summary)
    plots(rows,summary)


if __name__=="__main__":
    main()



