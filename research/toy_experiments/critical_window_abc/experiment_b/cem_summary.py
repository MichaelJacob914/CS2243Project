"""Summarize completed CEM fits using training seeds, never paths, as fit replicates."""
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

OUT=Path(__file__).resolve().parent/"cem"


def read(name):
    with (OUT/name).open(newline="") as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (OUT/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def main():
    by=defaultdict(lambda: defaultdict(list))
    for row in read("final.csv"):
        case=(int(row["K"]),row["schedule"],row["arm"],int(row["k"]),float(row["tol"]))
        by[case][int(row["seed"])].append([float(row["J"]),float(row["U"]),float(row["fit_seconds"])])
    summary=[]
    for case,seedrows in by.items():
        K,s,arm,k,tol=case
        val=np.array([np.mean(seedrows[z],axis=0) for z in sorted(seedrows)])
        base=by[K,s,arm,0,tol]
        gain=val[:,0]-np.array([np.mean(base[z],axis=0)[0] for z in sorted(seedrows)])
        diff=gain.mean()
        half=t.ppf(.975,len(gain)-1)*gain.std(ddof=1)/np.sqrt(len(gain))
        summary.append(dict(grid_steps=K,schedule=s,arm=arm,k=k,tol=tol,seeds=len(gain),
                            mean_J=val[:,0].mean(),sd_J=val[:,0].std(ddof=1),mean_U=val[:,1].mean(),
                            mean_gap=np.mean(val[:,1]-val[:,0]),J_minus_J0=diff,lower=diff-half,
                            upper=diff+half,mean_seconds_fit=val[:,2].mean()))
    write("summary.csv",summary)
    def nominal(row):
        return int(row["grid_steps"])==20 and row["schedule"]=="cosine" and row["arm"]=="native" and row["tol"]==.05
    nominal_rows=sorted([r for r in summary if nominal(r)],key=lambda r:r["k"])
    traces=defaultdict(list)
    times=defaultdict(list)
    for r in read("curves.csv"):
        if r["K"]=="20" and r["schedule"]=="cosine" and r["arm"]=="native":
            traces[int(r["k"]),int(r["queries"])].append(float(r["J"]))
            times[int(r["k"]),int(r["queries"])].append(float(r["fit_seconds"]))
    fig,ax=plt.subplots(1,3,figsize=(12,3.5),constrained_layout=True)
    for k in (0,2,6,11,19):
        ns=sorted(n for j,n in traces if j==k)
        ax[0].plot(np.array(ns)/1024,[np.mean(traces[k,n]) for n in ns],label=f"k={k}")
        ax[2].plot([np.mean(times[k,n]) for n in ns],[np.mean(traces[k,n]) for n in ns],label=f"k={k}")
    ax[0].set(xlabel="CEM training queries (units of 1,024)",ylabel="Checkpoint joint success",title="Privileged direct policy search")
    xx=[r["k"] for r in nominal_rows]
    ax[1].plot(xx,[r["mean_U"] for r in nominal_rows],label="Attainable ceiling")
    ax[1].errorbar(xx,[r["mean_J"] for r in nominal_rows],yerr=[r["sd_J"] for r in nominal_rows],
                   label="Final CEM +/- 1 seed SD",capsize=2)
    ax[1].set(xlabel="Intervention step",ylabel="Final-bank joint success",title="Achieved policy vs same-path oracle")
    ax[2].set(xlabel="Fit time (single CPU thread, seconds)",ylabel="Checkpoint joint success",title="Wall-clock frontier")
    for a in ax:
        a.legend(frameon=False,fontsize=8)
        a.set(ylim=(-.025,.67))
    for fmt in ("pdf","png"):
        fig.savefig(OUT/f"learning.{fmt}",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    main()

