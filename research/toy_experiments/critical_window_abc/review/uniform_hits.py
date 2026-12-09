"""Check the uniform-command hit-rate mechanism independently of the learned critics."""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
HERE=Path(__file__).resolve().parent

def main():
    t=np.arange(101)/100
    cos=np.cos((t+.008)*np.pi/(2*1.008))**2
    v=np.minimum(.999,1-cos[1:]/cos[:-1]).astype("f")
    levels=np.r_[np.cumprod(np.float32(1)-v,dtype=float).astype("f")[95::-5].astype(float),1.]
    steps=np.sqrt(levels[1:]*levels[:-1])+np.sqrt((1-levels[1:])*(1-levels[:-1]))
    def advance(x,a,b):
        m=np.sqrt(.75)
        p=1/(1+np.exp(-2*np.sqrt(a)*m*x/(1-.75*a)))
        den=(np.sqrt(a)*.25*x+(1-a)*m*(2*p-1))/(1-.75*a)
        return np.sqrt(b)*den+np.sqrt((1-b)/(1-a))*(x-np.sqrt(a)*den),np.sqrt(b)*den
    z=ndtri((np.arange(131072)+.5)/131072)
    u=z.copy(); cr=z*0; ue=z.copy(); ce=z*0
    tables=[]
    for k,(a,b) in enumerate(zip(levels,levels[1:])):
        suffix=steps[k:].prod()
        def exceed(x):
            for j in range(k,20): x=advance(x,levels[j],levels[j+1])[0]
            return x-.35/(.8*.75)
        required=brentq(exceed,0,10)
        for name in ("native","kick","physical25","physical50"):
            h=(np.sqrt(1-a) if k else 1) if name in ("native","kick") else (.25 if name=="physical25" else .5)
            rr,ee=(cr,ce) if name=="native" else (u,ue)
            route=np.clip((rr+h-required)/(2*h),0,1).mean()
            for mag in (.10,.30):
                lower=np.maximum(ee-h,(mag-.05)/(.25*suffix))
                upper=np.minimum(ee+h,(mag+.05)/(.25*suffix))
                land=np.maximum(0,upper-lower).mean()/(2*h)
                tables.append(dict(k=k,arm=name,goal_magnitude=mag,p_route=route,p_endpoint=land,p_joint=route*land))
        u,cr=advance(u,a,b)
        ce=np.sqrt(a*b)*ue
        ue*=steps[k]
    with (HERE/"uniform_hits.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=tables[0].keys())
        writer.writeheader();writer.writerows(tables)
    for k in (0,2,6,11):
        print(k,np.mean([row["p_joint"] for row in tables if row["k"]==k and row["arm"]=="native"]))

if __name__=="__main__":main()
