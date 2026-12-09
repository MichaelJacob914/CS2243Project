"""Independent k6 baseline replay accounting and reward-blind E selection.

PyTorch only deserializes archived CPU replay. No experiment code imported.
"""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit,ndtr,ndtri
import torch

HERE=Path(__file__).resolve().parent
ABC=HERE.parents[1]

def levels():
    c=np.cos((np.arange(101)/100+.008)*np.pi/(2.016))**2
    b=np.minimum(.999,1-c[1:]/c[:-1]).astype("f")
    return np.r_[np.cumprod(np.float32(1)-b,dtype=float).astype("f")[95::-5].astype(float),1.]

def move(x,a,b):
    m=np.sqrt(.75);p=expit(2*np.sqrt(a)*m*x/(1-.75*a))
    clean=(.25*np.sqrt(a)*x+m*(1-a)*(2*p-1))/(1-.75*a)
    return np.sqrt(b)*clean+np.sqrt((1-b)/(1-a))*(x-np.sqrt(a)*clean),np.sqrt(b)*clean

def prefix(x,k,aa):
    cr=np.zeros_like(x)
    for j in range(k): x,cr=move(x,aa[j],aa[j+1])
    return x,cr

def suffix(x,k,aa):
    for i in range(k,20): x=move(x,aa[i],aa[i+1])[0]
    return x

def grid_reference():
    aa=levels()
    je=np.sqrt(aa[1:]*aa[:-1])+np.sqrt((1-aa[1:])*(1-aa[:-1]))
    z=ndtri((np.arange(131072)+.5)/131072)
    rows=[]
    for k in range(20):
        u,c=prefix(z,k,aa);e=z*np.prod(je[:k]); ce=np.sqrt(aa[k]*aa[k-1])*np.prod(je[:max(k-1,0)])*z if k else z*0
        rad=np.sqrt(1-aa[k]) if k else 1.
        t=brentq(lambda x:suffix(x,k,aa)-7/12,0,20)
        authority=(np.abs(c)+t<rad).mean()
        pr=(c+rad>t).mean()
        random_r=np.clip((c+rad-t)/(2*rad),0,1).mean()
        rms=np.sqrt(np.mean((u-z)**2+(e-z)**2)/2)
        for g in (.10,.30):
            J=np.prod(je[k:])
            lo=(g-.05)/(.25*J);hi=(g+.05)/(.25*J)
            endpoint=((ce+rad>=lo)&(ce-rad<=hi)).mean()
            command_fraction=(np.maximum(0,np.minimum(ce+rad,hi)-np.maximum(ce-rad,lo))/(2*rad)).mean()
            rows.append(dict(k=k,mag=g,latent_raw_rms=rms,Q_safe=authority,oracle=pr*endpoint,uniform_joint=random_r*command_fraction))
    return rows

def contexts(seed,n=65536):
    # Original training stream: task indices first for the max 65,536-context bank.
    rng=np.random.default_rng(seed)
    ids=rng.integers(8,size=n)
    side=np.where(ids<4,-1,1)
    mag=np.where(ids%4<2,.1,.3)
    goal=np.where(ids%2,-mag,mag)*-1
    return side,goal,rng.standard_normal((n,2))

def main():
    rows=grid_reference()
    with (HERE/"grid_reference.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    eligible=[r for r in rows if r["k"] in (4,5,6) and r["mag"]==.1 and r["Q_safe"]>=.95]
    picked=max(eligible,key=lambda r:(r["latent_raw_rms"],-r["k"]))["k"]
    stats=[]
    for seed in range(2243200,2243205):
        p=ABC/"experiment_c"/"runs"/f"cpu_k6_s{seed}_native1_raw_n32768_u1"/"latest.pt"
        data=torch.load(p,map_location="cpu",weights_only=True)
        N=len(data["rewards"]);side,goal,z=contexts(seed)
        obs=goal[:N]; a=data["actions"].numpy(); label=data["rewards"].numpy().astype(bool)
        true=(.6*a[:,0]*side[:N]>.35)&(np.abs(.25*a[:,1]-obs)<=.05)
        assert np.array_equal(label,true)
        for mag in (.1,.3):
            for phase,r in [("warm",np.arange(N)<1024),("online",np.arange(N)>=1024)]:
                mask=r&(np.abs(obs)==mag)
                s=label&mask; ids=np.flatnonzero(s)
                stats.append(dict(seed=seed,mag=mag,phase=phase,n=int(mask.sum()),pos=int(s.sum()),rate=s.sum()/mask.sum(),first_label=int(ids[0]+1) if len(ids) else None))
    with (HERE/"baseline_replay.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=stats[0]);w.writeheader();w.writerows(stats)
    print("Selected",picked,[(r["k"],r["latent_raw_rms"],r["Q_safe"]) for r in eligible])
    print("k6",[(r["mag"],r["oracle"],r["uniform_joint"]) for r in rows if r["k"]==6])
    print("Hard online",[(r["seed"],r["pos"],r["n"]) for r in stats if r["mag"]==.3 and r["phase"]=="online"])
if __name__=="__main__": main()
