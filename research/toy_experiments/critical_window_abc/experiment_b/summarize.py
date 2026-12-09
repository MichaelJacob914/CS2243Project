"""Publish B's predeclared prediction tests and the oracle comparison figure."""
import csv
import matplotlib.pyplot as plt
import numpy as np
from oracle import HERE, p, save


def load(name):
    with (HERE/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    grid=p.Grid(20)
    levels=np.log(grid.a/(1-grid.a))
    diag=HERE.parent/"experiment_a"/"results"
    with (diag/"windows.csv").open() as f:
        windows=[x for x in csv.DictReader(f) if x["K"]=="20" and x["schedule"]=="cosine"
                 and x["actuator"]=="native" and float(x["budget"])==1 and x["flow"]=="False"
                 and x["clip"]=="False" and x["init"]=="normal"]
    def window(model,event):
        row=next(x for x in windows if x["model"]==model and x["event"]==event)
        return int(row["onset_k"]),int(row["end_k"])
    with (diag/"posterior.csv").open() as f:
        post=next(int(x["k"]) for x in csv.DictReader(f) if x["model"]=="route75" and
                  x["K"]=="20" and x["schedule"]=="cosine" and float(x["posterior_actual"])>=.75)
    prediction={"safe":window("route75","safe"),"sign":window("route75","sign"),
                "gaussian":window("gaussian","safe"),"posterior":(post,post)}
    rows=[]
    for data in load("deadlines.csv"):
        if data["arm"]!="native":
            continue
        loss=int(data["loss"]) if data["loss"] else None
        for method,(lo,hi) in prediction.items():
            distance="" if loss is None else levels[loss]-np.clip(levels[loss],levels[lo],levels[hi])
            result=("false_alarm" if loss is None else "hit" if lo-1<=loss<=hi+1 else "mistimed")
            rows.append(dict(**data,predictor=method,onset=lo,end=hi,classif=result,
                             missed_actual=(result=="mistimed"),logsnr_error=distance))
    save("predictions.csv",rows)
    curves=load("curves.csv")
    def series(arm,mag,metric):
        vals=[x for x in curves if float(x["d"])==.25 and x["arm"]==arm and float(x["mag"])==mag]
        return np.array([float(x[metric])*100 for x in vals])
    fig,ax=plt.subplots(1,3,figsize=(12,3.7),sharex=True,constrained_layout=True)
    for a in ax:
        a.axvspan(8,11,color="0.92")
        a.set(xlabel="Intervention step",xticks=[0,6,11,19],ylim=(-3,105))
    for mag in [.1,.29,.3,.31,.35]:
        ax[0].plot(series("native",mag,"joint_exact"),label=f"{mag:.2f}")
    for arm,label in [("native","Absolute"),("kick","Kick"),("physical25","Physical 0.25"),("physical50","Physical 0.50")]:
        ax[1].plot((series(arm,.1,"joint_exact")+series(arm,.3,"joint_exact"))/2,label=label)
    for arm,label,style in [("native","Original center","-"),("permute","Permuted","--"),("zero","Zeroed",":"),("goal_prior","Goal-centered","-.")]:
        ax[2].plot(series(arm,.3,"joint_paired"),style,label=label)
    ax[0].set(ylabel="Task success (%)",title="Native ceiling by |goal|")
    ax[1].set_title("Nominal population")
    ax[2].set_title("Counterfactuals: |goal| = 0.30")
    for a in ax:
        a.legend(frameon=False,fontsize=8)
    for ext in ["pdf","png"]:
        fig.savefig(HERE/f"oracle.{ext}",dpi=200)
    plt.close(fig)


if __name__=="__main__":
    main()
