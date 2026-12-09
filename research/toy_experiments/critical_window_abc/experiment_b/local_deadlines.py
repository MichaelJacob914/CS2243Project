"""Sensitivity only: validation reference local to each geometry AND stratum."""
import csv
import numpy as np
from scipy.special import logit
from oracle import analyze, bank, HERE, p, save


def main():
    grid=p.Grid(20)
    levels=logit(grid.a)
    with (HERE/"predictions.csv").open() as stream:
        predictions=list(csv.DictReader(stream))
    out=[]
    for d,b,tol,mags in ((.25,.35,.05,p.TARGETS),(.375,.40,.035,(.2,.35)),
                         (.375,.40,.075,(.2,.35))):
        valid=bank(2243101 if d==.25 else 2243105,mags)
        curves=np.asarray(analyze(grid,valid,d,b,tol,["native"],False,[])[0]["native"])
        final=np.load(HERE/f"paired_{tol}.npz")
        test=np.unpackbits(final["native"],axis=1).astype(bool)
        def mask(z,side,goal,label,sub):
            group=(.1,.3) if d==.25 else mags
            ix=np.isin(abs(goal),group if label=="mix" else [float(label)])
            if sub!="all":
                ix &= (z[:,0]*side<0)&(abs(.25*grid.prefix_e[-1]*z[:,1]-goal)<=tol)
            return ix
        for data in predictions:
            if float(data["tol"])!=tol:
                continue
            label,sub=data["pop"],data["stratum"]
            selected=np.argmax(curves[:,mask(*valid[:3],label,sub)].mean(1))
            scores=test[:,mask(final["z"],final["side"],final["goal"],label,sub)].mean(1)
            loss=next((k for k in range(selected+1,20) if np.all(scores[k:]<=scores[selected]-.05)),None)
            lo,hi=int(data["onset"]),int(data["end"])
            result="false_alarm" if loss is None else "hit" if lo-1<=loss<=hi+1 else "mistimed"
            out.append(dict(**{k:data[k] for k in ("tol","pop","stratum","predictor","onset","end")},
                            reference=selected,loss=loss,classif=result,
                            logsnr_error="" if loss is None else levels[loss]-np.clip(levels[loss],levels[lo],levels[hi])))
    save("local_deadline_sensitivity.csv",out)


if __name__=="__main__":
    main()
