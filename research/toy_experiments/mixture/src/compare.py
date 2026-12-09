"""Tabulate endpoint, neighboring-step, midpoint-rule and commitment contrasts."""
import csv
from itertools import groupby
from operator import itemgetter

import numpy as np
from scipy.optimize import minimize_scalar

from kernel import ROOT,CFG
from law import Law
from study import save


def read(name):
    with (ROOT/"results"/(name+".csv")).open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        for key in row:
            try:
                row[key]=float(row[key])
            except ValueError:
                pass
    return rows


def main():
    forward=[]
    for label,params in CFG["models"].items():
        law=Law(*params)
        for r in CFG["radii"]:
            for budget in ("physical","noise"):
                def gain(a):
                    return law.gain(a,r if budget=="physical" else r*np.sqrt(1-a))
                opt=minimize_scalar(lambda a:-gain(a),bounds=(0,1),method="bounded")
                a=max([0,opt.x,1],key=gain)
                forward.append(dict(model=label,radius=r,budget=budget,a_best=a,gain=gain(a),
                                    regret0=gain(a)-gain(0),regret1=gain(a)-gain(1)))
    save("continuous",forward)
    windows=read("windows")
    key=itemgetter("model","K","clip","budget","radius")
    summary=[]
    for (label,K,clip,budget,r),group in groupby(sorted(read("steering"),key=key),key):
        all_rows=list(group)
        feasible=[v for v in all_rows if np.isfinite(v["prediction"])]
        mid=next(v["mid"] for v in windows if v["model"]==label and v["K"]==K and v["feature"]=="finite_R")
        def ls(v):
            return np.log(v["a"]/(1-v["a"]))
        rule=min(all_rows,key=lambda v:abs(ls(v)-mid))
        best=max(feasible,key=itemgetter("prediction"))
        regret=lambda v:best["prediction"]-v["prediction"]
        neighbors=[regret(v) for v in feasible if abs(best["k"]-v["k"])==1]
        # Positive rescues are nested initial-normal intervals; paired contrast is Bernoulli.
        paired=regret(all_rows[0])
        crossing=next((v["k"] for v in all_rows if all(w["rescue"]<.1 for w in all_rows[int(v["k"]):])),np.nan)
        summary.append(dict(model=label,K=K,clip=clip,budget=budget,radius=r,k_best=best["k"],
                            gain=best["prediction"],empirical=best["empirical"],se=best["se"],
                            regret0=paired,paired_se0=np.sqrt(paired*(1-paired)/CFG["evaluation_size"]),
                            regret_last=regret(all_rows[-1]),nearest_regret=min(neighbors,default=np.nan),
                            midpoint_step=rule["k"],midpoint_regret=regret(rule),unachievable=len(all_rows)-len(feasible),
                            commitment_k=crossing))
        for feature in ("sign_R","plan","steer"):
            location=next(v["mid"] for v in windows if v["model"]==label and v["K"]==K and v["feature"]==feature)
            choice=min(all_rows,key=lambda v:abs(ls(v)-location))
            summary[-1][feature+"_step"]=choice["k"]
            summary[-1][feature+"_regret"]=regret(choice)
        # RMS per unit kick is a simple output-sensitivity rule, not boundary mass.
        sensitivity=max(feasible,key=lambda v:v["eval_rms"]/v["w"])
        density=max(feasible,key=lambda v:v["prefix_density"]*v["h"])
        summary[-1].update(sensitivity_step=sensitivity["k"],sensitivity_regret=regret(sensitivity),
                           density_step=density["k"],density_regret=regret(density))
    save("comparisons",summary)


if __name__=="__main__":
    main()

