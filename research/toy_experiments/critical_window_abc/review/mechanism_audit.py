"""Independent geometry and mechanism check on saved B final paths, not just CSV means."""
from pathlib import Path
import csv
import json
import numpy as np
HERE=Path(__file__).resolve().parent
B=HERE.parent/"experiment_b"

def main():
    x=np.arange(101)/100
    q=np.cos((x+.008)/1.008*np.pi/2)**2
    beta=np.minimum(.999,1-q[1:]/q[:-1]).astype(np.float32)
    aa=np.cumprod(np.float32(1)-beta,dtype=np.float64).astype(np.float32)
    levels=np.r_[aa[np.arange(95,-1,-5)].astype(float),1.]
    def step(y,k):
        a,b=levels[k:k+2]
        v=1-.75*a
        m=np.sqrt(.75)
        posprob=1/(1+np.exp(-2*np.sqrt(a)*m*y/v))
        clean=(.25*np.sqrt(a)*y+(1-a)*m*(2*posprob-1))/v
        return np.sqrt(b)*clean+np.sqrt((1-b)/(1-a))*(y-np.sqrt(a)*clean), np.sqrt(b)*clean
    def suffix(x,k):
        for i in range(k,20): x=step(x,i)[0]
        return x
    J=np.sqrt(levels[1:]*levels[:-1])+np.sqrt((1-levels[1:])*(1-levels[:-1]))
    mismatches=0; checks=0; mechanism={}
    with (B/"rms.csv").open() as f: matched={int(row["k"]):float(row["matched"]) for row in csv.DictReader(f)}
    for tol in (.05,.035,.075):
        raw=np.load(B/f"paired_{tol}.npz")
        side,g,z,perm=(raw[key] for key in ("side","goal","z","perm"))
        d,b=(.25,.35) if tol==.05 else (.375,.40)
        base_r=suffix(z[:,0],0); natural=.25*J.prod()*z[:,1]
        route_ok=side*base_r>b/(.8*(1-d))
        u=z[:,0].copy(); center=np.zeros_like(u)
        for k in range(20):
            if k not in (0,2,6,11,19):
                u,center=step(u,k)
                continue
            s=1. if k==0 else np.sqrt(1-levels[k])
            a=levels[k]
            je=J[k:].prod()
            ue=J[:k].prod()*z[:,1]
            ce=ue*0 if k==0 else np.sqrt(a*levels[k-1])*J[:k-1].prod()*z[:,1]
            for arm in [name for name in raw.files if name not in ("z","goal","side","perm")]:
                h={"physical25":.25,"physical50":.50}.get(arm,s)
                if arm=="rms":
                    if not np.isfinite(matched[k]): continue
                    h*=matched[k]
                physical=arm in ("physical25","physical50","kick")
                rr=u if physical else center
                r=suffix(rr+side*h,k)
                safe=side*r>b/(.8*(1-d))
                ee=ue if physical else ce
                if arm=="zero": ee=np.zeros_like(ee)
                if arm=="permute": ee=ce[perm]
                shifted=arm=="goal_prior"
                mu=g/.25 if shifted else 0.
                if shifted and k:
                    # Translate terminal endpoint for this arm using only trajectory-centering identities.
                    offset=mu*(1-np.sqrt(levels[0])*np.sqrt(a*levels[k-1])*J[:k-1].prod()*je)
                else:
                    offset=mu*(1-np.sqrt(a)*je)
                ylo=.25*(je*(ee-h)+offset); yhi=.25*(je*(ee+h)+offset)
                end=(ylo<=g+tol)&(yhi>=g-tol)
                actual=safe & end
                prec=np.abs((natural+(.25*mu)*(1-np.sqrt(levels[0])*J.prod()))-g)<=tol
                if arm=="pass": actual |= prec&route_ok
                stored=np.unpackbits(raw[arm],axis=1,count=len(side)).astype(bool)
                # Attainable RMS scales form a sparse ordered set.
                ix=sum(np.isfinite(matched[j]) for j in range(k)) if arm=="rms" else k
                mismatches+=np.count_nonzero(actual!=stored[ix]); checks+=len(actual)
                if k==6 and tol==.05 and arm in ("native","permute","zero","goal_prior"):
                    hard=np.abs(g)==.30; wrong=side*z[:,0]<0
                    good=hard & wrong & prec; bad=hard & wrong & ~prec
                    mechanism[arm]=dict(success_on_wrong_good=actual[good].mean(),success_on_wrong_bad=actual[bad].mean(),
                       share_of_all_hard_successes_on_imprecise=np.sum(actual[hard] & ~prec[hard])/np.sum(actual[hard]) if np.any(actual[hard]) else None)
            u,center=step(u,k)
    report=dict(path_condition_checks=checks,bit_mismatches=int(mismatches),hard_goal_step6=mechanism)
    print(report)
    (HERE/"mechanism_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    assert not mismatches

if __name__=="__main__": main()
