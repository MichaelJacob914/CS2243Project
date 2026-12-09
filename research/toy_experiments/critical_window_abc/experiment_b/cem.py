"""Secondary privileged diagonal cross-entropy search. Single CPU, no interpolation."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"

from pathlib import Path
from time import perf_counter
import csv
import sys
import numpy as np
import torch
from scipy.special import logit, expit
from oracle import HERE, p

OUT=HERE/"cem"
SEEDS=range(2243200,2243205)
DIM=7*2+8*7+8+8*2+2


def grid(K,schedule):
    g=p.Grid(K)
    if schedule=="logsnr":
        g.a=expit(np.linspace(logit(g.a[0]),logit(g.a[-1]),K))
        g.b=np.r_[g.a[1:],1.]
        step=np.sqrt(g.a*g.b)+np.sqrt((1-g.a)*(1-g.b))
        g.prefix_e=np.r_[1.,np.cumprod(step)]
        g.suffix_e=np.cumprod(step[::-1])[::-1]
        # The network gets the alpha through its timestep lookup, not its index.
        g.model.alphas_cumprod=g.model.alphas_cumprod.clone()
        g.model.alphas_cumprod[g.model.ddim_t]=torch.from_numpy(g.a)
        g.model.ddim_alphas=torch.from_numpy(g.a)
        g.model.ddim_alphas_prev=torch.from_numpy(g.b)
        g.model.ddim_sqrt_one_minus_alphas=torch.from_numpy(np.sqrt(1-g.a))
    return g


def observations(d,goal,z,width=.25,height=.35,tol=.05):
    return np.column_stack((d,goal/np.sqrt(.05),np.full(len(d),width/.25),
                            np.full(len(d),height/.35),np.full(len(d),tol/.05),z))


def contexts(seed):
    rng=np.random.default_rng(seed)
    n=32*64
    return observations(rng.choice([-1.,1.],n),rng.choice([-.30,-.10,.10,.30],n),
                        rng.standard_normal((n,2)))


def actor(weights,x):
    """Batch of proposals applied to one common batch of feature rows."""
    w=weights.reshape(-1,DIM)
    linear,hidden,bias,out,intercept=np.split(w,[14,70,78,94],axis=1)
    features=np.tanh(x@hidden.reshape(-1,7,8)+bias[:,None,:])
    return np.tanh(x@linear.reshape(-1,7,2)+features@out.reshape(-1,8,2)+intercept[:,None,:])


def prepare(g,k,x,arm):
    r,e=x[:,-2:].T
    u=np.stack((g.center(r,k,False),g.prefix_e[k]*e),axis=-1)
    cr=g.center(r,k,True)
    ce=(np.sqrt(g.a[k]*g.a[k-1])*g.prefix_e[k-1]*e if k else np.zeros_like(e))
    c=np.stack((cr,ce),axis=-1)
    h=np.sqrt(1-g.a[k]) if k else 1.
    radius={"native":h,"kick":h,"physical25":.25,"physical50":.50}[arm]
    return (c if arm=="native" else u),radius,c,h


def score(g,k,x,origin,h,cmd):
    yr=origin[:,0]+h*cmd[...,0]
    ye=origin[:,1]+h*cmd[...,1]
    r=g.route(yr,k,g.K)
    landing=.25*g.suffix_e[k]*ye
    safe=.8*(1-.25*x[:,2])*x[:,0]*r-.35*x[:,3]
    end=.05*x[:,4]-abs(landing-np.sqrt(.05)*x[:,1])
    reward=(safe>0)&(end>=0)
    violation=np.maximum(0,-safe)/(.35*x[:,3])+np.maximum(0,-end)/(.05*x[:,4])
    return reward,violation,r,landing


def final_banks():
    result={}
    for tol in (.05,.035,.075):
        data=np.load(HERE/f"paired_{tol}.npz")
        mask=np.isin(abs(data["goal"]),(.10,.30)) if tol==.05 else np.ones(len(data["goal"]),bool)
        d,b=(.25,.35) if tol==.05 else (.375,.4)
        result[tol]=observations(data["side"][mask],data["goal"][mask],data["z"][mask],d,b,tol)
    return result


def run_case(g,k,arm,seed,banks,diagnostic):
    key=f'{g.K}_{g.name}_{k}_{arm}_{seed}'
    training=contexts(seed)
    begin=perf_counter()
    center,scale,_,_=prepare(g,k,training,arm)
    setup=perf_counter()-begin
    rng=np.random.default_rng(seed+413)
    mean=np.zeros(DIM)
    sd=np.ones(DIM)
    rows=[]
    elapsed=0.
    evaluate_time=0.
    for j in range(33):
        if j in (0,1,2,4,8,16,24,32):
            ev_start=perf_counter()
            x,ready,step,ceiling=diagnostic
            hit,_,_,_=score(g,k,x,ready,step,actor(mean,x)[0])
            evaluate_time+=perf_counter()-ev_start
            rows.append(dict(case=key,K=g.K,schedule=g.name,k=k,arm=arm,seed=seed,round=j,
                             queries=j*32*64,denoiser_equiv=j*32*64*g.K,J=hit.mean(),U=ceiling,
                             gap=ceiling-hit.mean(),fit_seconds=setup+elapsed,curve_eval_seconds=evaluate_time,
                             cumulative_curve_queries=len(rows)*len(x)+len(x)))
        if j==32:
            break
        start=perf_counter()
        proposals=mean+sd*rng.standard_normal((32,DIM))
        sl=slice(64*j,64*(j+1))
        ok,violation,_,_=score(g,k,training[sl],center[sl],scale,actor(proposals,training[sl]))
        # Primary sort: most successes. Among ties: smallest mean normalized violation.
        elite=np.lexsort((np.arange(32),violation.mean(1),-ok.sum(1)))[:8]
        mean=.5*mean+.5*proposals[elite].mean(0)
        sd=np.maximum(.05,.5*sd+.5*proposals[elite].std(0))
        elapsed+=perf_counter()-start
    endrows=[]
    for tol,x in banks.items():
        start=perf_counter()
        origin,h,c,s=prepare(g,k,x,arm)
        cmd=actor(mean,x)[0]
        hits,_,r,landing=score(g,k,x,origin,h,cmd)
        ceiling=achievable(g,k,x,origin,h)
        assert np.all(~hits|ceiling)
        # Independently execute near the route and both landing edges; exact
        # smooth suffixes were already used for all training and test decisions.
        safe=.8*(1-.25*x[:,2])*x[:,0]*r-.35*x[:,3]
        end=.05*x[:,4]-abs(landing-np.sqrt(.05)*x[:,1])
        ix=np.unique(np.r_[np.argsort(abs(safe))[:24],np.argsort(abs(end))[:24]])
        w=(origin[ix]+h*cmd[ix]-c[ix])/s
        out=p.steered_ddim_sample(g.model,{},torch.from_numpy(x[ix,None,-2:].copy()),k,
                                  torch.from_numpy(w[:,None,:]))[:,0,:].numpy()
        err=np.max(abs(out-np.column_stack((r[ix],4*landing[ix]))))
        assert err<1e-10,err
        for (side,goal) in np.unique(x[:,:2],axis=0):
            sub=(x[:,0]==side)&(x[:,1]==goal)
            endrows.append(dict(case=key,K=g.K,schedule=g.name,k=k,arm=arm,seed=seed,tol=tol,
                                side=int(side),goal=goal*np.sqrt(.05),n=sub.sum(),J=hits[sub].mean(),
                                U=ceiling[sub].mean(),gap=(ceiling[sub].astype(float)-hits[sub]).mean(),
                                queries=65536,denoiser_equiv=65536*g.K,fit_seconds=setup+elapsed,
                                test_seconds_to_scoring=perf_counter()-start,sampler_probes=len(ix),
                                max_coefficient_error=err))
    return key,mean,rows,endrows


def achievable(g,k,x,center,h):
    # Evaluate interval endpoints forward: no reward/ceiling goes into parameter search.
    best_r=g.route(center[:,0]+h*x[:,0],k,g.K)
    lo=.25*g.suffix_e[k]*(center[:,1]-h)
    hi=.25*g.suffix_e[k]*(center[:,1]+h)
    goal=np.sqrt(.05)*x[:,1]
    return (.8*(1-.25*x[:,2])*x[:,0]*best_r>.35*x[:,3]) & (hi>=goal-.05*x[:,4]) & (lo<=goal+.05*x[:,4])


def save(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    final=final_banks()
    diag=np.concatenate([contexts(2243150),contexts(2243151)])
    curve,results,weights=[],[],{}
    ref=logit(p.Grid(20).a)
    cases=[(20,"cosine",("native",))]
    cases.append((20,"cosine",("kick","physical25","physical50")))
    cases += [(K,s,("native",)) for K in (8,20,40,96) for s in ("cosine","logsnr") if (K,s)!=(20,"cosine")]
    for K,s,arms in cases:
        g=grid(K,s)
        g.name=s
        for arm in arms:
            ks=(range(20) if (K,s,arm)==(20,"cosine","native") else
                sorted(set(np.argmin(abs(logit(g.a)-ref[j])) for j in (0,2,6,11,19))))
            for k in ks:
                co,h,_,_=prepare(g,k,diag,arm)
                ready=(diag,co,h,achievable(g,k,diag,co,h).mean())
                for seed in SEEDS:
                    key,w,trace,finals=run_case(g,k,arm,seed,final,ready)
                    weights[key]=w
                    curve.extend(trace)
                    results.extend(finals)
            print(K,s,arm,len(weights),"fits",flush=True)
            save("curves.csv",curve)
            save("final.csv",results)
            np.savez_compressed(OUT/"weights.npz",**weights)


if __name__=="__main__":
    main()
