"""Replay all nominal trained C actors with independent NumPy network and FP64 DDIM.

PyTorch is used only to deserialize CPU weights. No experiment code or lookup tables.
"""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[key]="1"
import argparse
import json
from pathlib import Path
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
C=HERE.parent/"experiment_c"

def contexts(seed,tol):
    train=tol==.05
    mags=(.1,.3) if train else (.2,.35)
    d,b=(.25,.35) if train else (.375,.4)
    tasks=np.array([(side,sign*mag) for side in (-1,1) for mag in mags for sign in (-1,1)])
    side,g=np.repeat(tasks,4096,axis=0).T
    z=np.random.default_rng(seed).standard_normal((len(g),2)).astype("f")
    inp=np.column_stack([side,g/.25,np.full(len(g),d/.25),np.full(len(g),b/.35),np.full(len(g),tol/.05),z]).astype("f")
    return inp,side,g,z,d,b,tol

def actor(s,x):
    for linear,norm in ((0,1),(3,4)):
        a=x@s[f"latent.{linear}.weight"].T+s[f"latent.{linear}.bias"]
        x=np.tanh((a-a.mean(1,keepdims=True))/np.sqrt(a.var(1,keepdims=True)+1e-5)*s[f"latent.{norm}.weight"]+s[f"latent.{norm}.bias"])
    return np.tanh(x@s["mean.weight"].T+s["mean.bias"])

def main(all_completed=False):
    th=json.loads((C/"threshold.json").read_text())
    cases=[contexts(th["seeds"]["final"] if tol==.05 else th["seeds"]["geometry"],tol)
           for tol in (.05,.035,.075)]
    f=np.cos((np.arange(101)/100+.008)/1.008*np.pi/2)**2
    beta=np.minimum(.999,1-f[1:]/f[:-1]).astype("f")
    aa=np.r_[np.cumprod(np.float32(1)-beta,dtype=float).astype("f")[95::-5].astype(float),1.]
    def step(x,i):
        a,b=aa[i:i+2];m=np.sqrt(.75);v=1-.75*a
        prob=1/(1+np.exp(-2*np.sqrt(a)*m*x/v))
        den=(np.sqrt(a)*.25*x+(1-a)*m*(2*prob-1))/v
        return np.sqrt(b)*den+np.sqrt((1-b)/(1-a))*(x-np.sqrt(a)*den),np.sqrt(b)*den
    je=np.sqrt(aa[1:]*aa[:-1])+np.sqrt((1-aa[1:])*(1-aa[:-1]))
    N=0;nseeds=0;max_error=0;count_by_type={}
    pattern="cpu_k*/final.json" if all_completed else "cpu_k*_s*_native1_raw_n32768_u1/final.json"
    for p in sorted((C/"runs").glob(pattern)):
        meta=json.loads(p.read_text());k=meta["k"];nseeds+=1
        kind=f'{meta["arm"]}_{meta["bound"]}_{meta["mode"]}_n{meta["horizon"]}_u{meta["ratio"]}'
        count_by_type[kind]=count_by_type.get(kind,0)+1
        s={n:x.numpy() for n,x in torch.load(p.parent/f'models_{meta["horizon"]}.pt',map_location="cpu",weights_only=True)["actor"].items()}
        for x,side,g,z,d,b,tol in cases:
            ref=meta["untouched"] if tol==.05 else meta["held_out"][str(tol)]
            assert meta["mode"] in ("raw","omit")
            w=actor(s,x if meta["mode"]=="raw" else x[:,:5]).astype(float)
            r,e=z.T.astype(float);cr=np.zeros_like(r);ce=np.zeros_like(e)
            for j in range(k):
                r,cr=step(r,j);ce=np.sqrt(aa[j]*aa[j+1])*e;e=e*je[j]
            h=meta["bound"]*(1. if k==0 else np.sqrt(1-aa[k]))
            if meta["arm"]=="physical": cr,ce,h=r,e,meta["bound"]
            r=cr+h*w[:,0];e=(ce+h*w[:,1])*je[k:].prod()
            for j in range(k,20): r=step(r,j)[0]
            hit=(.8*(1-d)*side*r>b) & (np.abs(.25*e-g)<=tol)
            observed=hit.reshape(8,-1).mean(1)
            max_error=max(max_error, np.abs(observed-np.array(ref["by_task"])).max())
            N+=len(g)
    result=dict(completed_runs=nseeds,by_regime=count_by_type,actor_trajectory_checks=N,max_abs_signed_task_success_error=max_error,
                tests=["untouched_nominal","heldout_narrow","heldout_wide"])
    dst="all_actors_audit.json" if all_completed else "actors_audit.json"
    (HERE/dst).write_text(json.dumps(result,indent=2)+"\n")
    print(result)
    assert (nseeds>=20 if all_completed else nseeds==20) and max_error<=1/4096

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--all-completed",action="store_true")
    main(p.parse_args().all_completed)
