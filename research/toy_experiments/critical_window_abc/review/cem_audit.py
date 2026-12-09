"""Independently replay saved CEM actors and check signed-task means/seed inference."""
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import csv
import json
import numpy as np
from scipy.special import expit,logit
from scipy.stats import t
HERE=Path(__file__).resolve().parent
B=HERE.parent/"experiment_b"

def schedule(k,kind):
    latent=np.arange(101)/100
    f=np.cos((latent+.008)*np.pi/(2.016))**2
    b=np.minimum(1-f[1:]/f[:-1],.999).astype("f")
    aa=np.cumprod(np.float32(1)-b,dtype=float).astype("f")[np.rint(np.linspace(95,0,k)).astype(int)].astype(float)
    if kind=="logsnr": aa=expit(np.linspace(logit(aa[0]),logit(aa[-1]),k))
    return np.r_[aa,1.]

def step(x,a,b):
    p=expit(2*np.sqrt(.75*a)*x/(1-.75*a))
    clean=(.25*np.sqrt(a)*x+np.sqrt(.75)*(1-a)*(2*p-1))/(1-.75*a)
    return np.sqrt(b)*clean+np.sqrt((1-b)/(1-a))*(x-np.sqrt(a)*clean),np.sqrt(b)*clean

def main():
    with (B/"cem/final.csv").open() as f:
        stats={(r["case"],float(r["tol"]),int(r["side"]),round(float(r["goal"]),3)):r for r in csv.DictReader(f)}
    weights=np.load(B/"cem/weights.npz"); checked=0; err=0.;nominal={}
    for tol in (.05,.035,.075):
        raw=np.load(B/f"paired_{tol}.npz")
        use=np.isin(np.abs(raw["goal"]),(.1,.3)) if tol==.05 else np.ones(len(raw["goal"]),bool)
        side=raw["side"][use];g=raw["goal"][use];z=raw["z"][use]
        d,b=(.25,.35) if tol==.05 else (.375,.4)
        x=np.column_stack([side,g/np.sqrt(.05),np.full(len(g),d/.25),np.full(len(g),b/.35),np.full(len(g),tol/.05),z])
        for name in weights.files:
            K,sched,k,arm,seed=name.split("_")
            K,k,seed=map(int,(K,k,seed))
            # All five seeds at primary points and representative other schedules/actuators.
            primary=K==20 and sched=="cosine" and arm=="native" and k in (0,2,6,11,19)
            secondary=seed==2243200 and not primary and k>0 and ((K==20 and k==6) or (K in (8,40,96) and k in (2,12,30)))
            if not (primary or secondary): continue
            v=weights[name]
            h=np.tanh(x@v[14:70].reshape(7,8)+v[70:78])
            w=np.tanh(h@v[78:94].reshape(8,2)+x@v[:14].reshape(7,2)+v[-2:])
            aa=schedule(K,sched)
            je=np.sqrt(aa[:-1]*aa[1:])+np.sqrt((1-aa[:-1])*(1-aa[1:]))
            r=z[:,0];e=z[:,1];cr=np.zeros_like(r);ce=np.zeros_like(e)
            for i in range(k):
                r,cr=step(r,aa[i],aa[i+1]);ce=np.sqrt(aa[i]*aa[i+1])*e;e=e*je[i]
            if arm=="native": r,e=cr,ce
            radius={"physical25":.25,"physical50":.5}.get(arm,1. if k==0 else np.sqrt(1-aa[k]))
            r,e=r+radius*w[:,0],e+radius*w[:,1]
            for i in range(k,K): r=step(r,aa[i],aa[i+1])[0]
            e=e*np.prod(je[k:])
            hit=(.8*(1-d)*r*side>b)&(np.abs(.25*e-g)<=tol)
            for sign in (-1,1):
                for goal in np.unique(g):
                    sub=(side==sign)&(g==goal)
                    row=stats[name,tol,sign,goal]
                    assert int(row["queries"])==65536 and sub.sum()==int(row["n"])
                    err=max(err,abs(hit[sub].mean()-float(row["J"])))
                    checked+=int(sub.sum())
            if primary and tol==.05: nominal[k,seed]=hit.mean()
    delta=np.array([nominal[6,s]-nominal[0,s] for s in range(2243200,2243205)])
    half=t.ppf(.975,4)*delta.std(ddof=1)/np.sqrt(5)
    report=dict(saved_fits=len(weights.files),path_conditions_recomputed=checked,max_task_discrepancy=err,
                k6_minus_0=delta.mean(),lower=delta.mean()-half,upper=delta.mean()+half,
                five_seed_native_mean={k:np.mean([v for (j,s),v in nominal.items() if j==k]) for k in (0,2,6,11,19)})
    (HERE/"cem_audit.json").write_text(json.dumps(report,indent=2)+"\n");print(report)
    assert err==0

if __name__=="__main__":main()
