"""Replay D/E/F policy outputs independently of the implementation agents.

F: all 3,840 signed-task cells, direct output evaluation of every tested actor,
full route/landing population integration, and paired raw contrast calculations.
"""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
import csv,itertools,json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from scipy.stats import t
import torch
from base_audit import levels,prefix,suffix
HERE=Path(__file__).resolve().parent
FOLLOW=HERE.parent
ABC=HERE.parents[1]

def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def actor(weights,x):
    for a,b in ((0,1),(3,4)):
        y=x@weights[f"latent.{a}.weight"].T+weights[f"latent.{a}.bias"]
        x=np.tanh((y-y.mean(1,keepdims=True))/np.sqrt(y.var(1,keepdims=True)+1e-5)*weights[f"latent.{b}.weight"]+weights[f"latent.{b}.bias"])
    return np.tanh(x@weights["mean.weight"].T+weights["mean.bias"])
def weights(p):
    return {k:v.numpy() for k,v in torch.load(p,map_location="cpu",weights_only=True)["actor"].items()}
def obs_for(bank,goals,d,b,tol,N=4096):
    tasks=np.array([(side,sgn*g) for side in (-1,1) for g in goals for sgn in (-1,1)])
    side,goal=np.repeat(tasks,N,axis=0).T
    return np.column_stack((side,goal/.25,np.full(len(goal),d/.25),np.full(len(goal),b/.35),np.full(len(goal),tol/.05),bank)).astype("f"),side,goal
def suffix_cut(aa,k,d,b):
    bound=b/(.8*(1-d))
    return brentq(lambda x:suffix(x,k,aa)-bound,0,20)
def main():
    aa=levels(); je=np.sqrt(aa[:-1]*aa[1:])+np.sqrt((1-aa[:-1])*(1-aa[1:]))
    rows=read(FOLLOW/"f/by_seed_and_task.csv")
    ref={(int(r["k"]),int(r["seed"]),float(r["d"]),float(r["b"]),r["goals"],float(r["tol"]),int(r["side"]),float(r["goal"])):r for r in rows}
    N=4096;bank=np.random.default_rng(2243701).standard_normal((8*N,2)).astype("f")
    n=0; checked=0; max_oracle=0; max_rate=0; max_rescore=0
    computed={}
    for k in (0,2,6,11):
        model={s:weights(ABC/"experiment_c"/"runs"/f"cpu_k{k}_s{s}_native1_raw_n32768_u1/models_32768.pt") for s in range(2243200,2243205)}
        frozen_commands={}
        zr,ze=bank.T.astype(float);cr=prefix(zr,k,aa)[1]
        s=np.sqrt(1-aa[k]) if k else 1.;coef=np.sqrt(aa[k]*aa[k-1])*np.prod(je[:max(k-1,0)]) if k else 0
        J=np.prod(je[k:])
        for d,b,group,tol in itertools.product((.25,.375),(.35,.40),("original","changed"),(.035,.05,.075)):
            mags=(.10,.30) if group=="original" else (.20,.35)
            x,side,g=obs_for(bank,mags,d,b,tol)
            tc=suffix_cut(aa,k,d,b)
            if not k: qr=float(s>tc)
            else:
                f=lambda z:prefix(z,k,aa)[1]+s-tc
                qr=1. if f(-12)>=0 else (0. if f(12)<=0 else ndtr(-brentq(f,-12,12)))
            lo,hi=(g-tol)/(.25*J)-s,(g+tol)/(.25*J)+s
            qe=ndtr(hi/coef)-ndtr(lo/coef) if coef else ((lo<=0)&(0<=hi)).astype(float)
            for seed,w in model.items():
                cmd=actor(w,x)
                rq=side*(cr+s*cmd[:,0])>tc
                ep=np.abs(.25*J*(coef*ze+s*cmd[:,1])-g)<=tol
                out=(rq&ep)
                if (group,seed) not in frozen_commands:
                    default_x=obs_for(bank,mags,.25,.35,.05)[0]
                    frozen_commands[group,seed]=actor(w,default_x)
                baseline_cmd=frozen_commands[group,seed]
                rescore=(side*(cr+s*baseline_cmd[:,0])>tc)&(np.abs(.25*J*(coef*ze+s*baseline_cmd[:,1])-g)<=tol)
                values=out.reshape(8,-1).mean(1)
                computed[k,seed,d,b,group,tol]=values.mean()
                for j in range(8):
                    idx=j*N
                    row=ref[k,seed,d,b,group,tol,int(side[idx]),g[idx]];sl=slice(idx,idx+N)
                    max_rate=max(max_rate,abs(float(row["joint"])-values[j]),abs(float(row["route"])-rq[sl].mean()),abs(float(row["endpoint"])-ep[sl].mean()))
                    max_oracle=max(max_oracle,abs(float(row["oracle_joint"])-qr*qe[idx]))
                    max_rescore=max(max_rescore,abs(rescore[sl].mean()-float(row['rescore_nominal'])))
                    n+=1;checked+=N
    def collect(k,seed,case):return computed[k,seed,*case]
    exact_diff=0; ncomp=0
    base=(.25,.35,"original",.05); ob=(.375,.4,"original",.05); ta=(.25,.35,"changed",.05);both=(.375,.4,"changed",.05)
    def effects(k,seed,label):
        u=lambda c:collect(k,seed,c)
        if label=="obstacle_x_target":return u(both)-u(ob)-u(ta)+u(base)
        cells=dict(width_only=(.375,.35,"original",.05),height_only=(.25,.4,"original",.05),obstacle_only=ob, targets_only=ta,combined=both,narrow_only=(.25,.35,"original",.035),wide_only=(.25,.35,"original",.075))
        return u(cells[label])-u(base)
    for r in read(FOLLOW/"f/paired_effects.csv"):
        if r["metric"]!="joint":continue
        a=np.array([effects(int(r["k"]),seed,r["contrast"]) for seed in range(2243200,2243205)])
        half=t.ppf(.975,4)*a.std(ddof=1)/np.sqrt(5)
        exact_diff=max(exact_diff,abs(a.mean()-float(r["mean"])),abs(a.mean()-half-float(r["lower"])),abs(a.mean()+half-float(r["upper"])))
        ncomp+=1
    report=dict(task_cells=n,actor_paths=checked,maximum_task_rate_error=max_rate,max_rescore_error=max_rescore,max_oracle_error=max_oracle,paired_effects=ncomp,max_paired_error=exact_diff)
    print(report)
    (HERE/"factorial_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    assert n==3840 and max_rate<=1/N and max_rescore<=1/N and max_oracle<1e-10 and exact_diff<1e-4
if __name__=="__main__":main()
