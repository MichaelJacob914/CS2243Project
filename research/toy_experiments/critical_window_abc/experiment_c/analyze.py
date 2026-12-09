"""Seed-level paired summaries. Only complete cohorts can produce group results."""
import csv
import itertools
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t
from environment import SEEDS
from train import ROOT


def save(name, rows):
    if not rows:
        return
    dest=ROOT/name
    tmp=dest.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp,dest)


def interval(values):
    x = np.asarray(values)
    mean = np.mean(x)
    half = t.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
    # For small samples explicitly expose the discreteness of paired evidence.
    signed = np.array(list(itertools.product((-1,1),repeat=len(x)))) @ x /len(x)
    return dict(mean=float(mean), lo=float(mean-half),hi=float(mean+half),
                signflip_p=float(np.mean(abs(signed)>=abs(mean)-1e-14)))


def crossing(n, clock, J, threshold):
    above = J > threshold
    ix = np.flatnonzero(above[:-1] & above[1:])
    j = ix[0] if len(ix) else -1
    return bool(len(ix)),int(n[j]),float(clock[j])


def load_data():
    data = {}
    thresholds = json.loads((ROOT/"threshold.json").read_text())
    metrics = []
    with (ROOT.parent/"experiment_b"/"curves.csv").open() as f:
        oracle_table=list(csv.DictReader(f))
    for f in sorted((ROOT/"runs").glob("*/final.json")):
        d = json.loads(f.read_text())
        with (f.parent/"curve.csv").open() as fp:
            rows=list(csv.DictReader(fp))
        def col(key):
            return np.array([float(row[key]) for row in rows])
        n,J,seconds=col("n"),col("J"),col("training_sec")
        assert len(n)==d["horizon"]//1024+1 and n[-1]==d["horizon"]
        assert np.all(col("reward_queries")==n)
        assert np.all(col("updates")==d["ratio"]*np.maximum(n-1024,0))
        key=d["arm"],d["bound"],d["mode"],d["horizon"],d["ratio"]
        data.setdefault(key,{}).setdefault(d["seed"],{})[d["k"]]=(n,J,seconds,rows,d)
        cells=np.asarray(d["untouched"]["by_task"]).reshape(2,2,2)
        arm_name="native" if key[0]=="native" else f"physical{round(100*key[1])}"
        u=float(np.mean([float(r["joint_exact"]) for r in oracle_table if r["arm"]==arm_name and
                         float(r["d"])==.25 and float(r["tol"])==.05 and
                         float(r["mag"]) in (.10,.30) and int(r["k"])==d["k"]]))
        it=dict(arm=key[0],bound=key[1],mode=key[2],horizon=key[3],ratio=key[4],
                seed=d["seed"],k=d["k"],J_final=J[-1],J_untouched=d["untouched"]["J"],
                base=d["untouched"]["base"],gain=d["untouched"]["J"]-d["untouched"]["base"],
                arm_U=u,own_shortfall=u-d["untouched"]["J"],
                positive_replay=float(rows[-1]["positive_replay"]),
                early_auc=np.trapezoid(J[n<=16384],n[n<=16384])/16384,
                J_32768=J[n==32768][0],training_sec=seconds[-1],wall_sec=d["wall_sec"],
                loose_transfer=d["held_out"]["0.075"]["J"],tight_transfer=d["held_out"]["0.035"]["J"],
                saturation=d["untouched"]["saturation"],vertex_rms=d["untouched"]["rms_vertex"])
        it.update(J_easy=cells[:,0,:].mean(),J_hard=cells[:,1,:].mean())
        for label,tolerance in (("tight",.035),("loose",.075)):
            held=[float(r["joint_exact"]) for r in oracle_table if r["arm"]==arm_name and
                  float(r["d"])==.375 and float(r["tol"])==tolerance and
                  float(r["mag"]) in (.20,.35) and int(r["k"])==d["k"]]
            it[label+"_transfer_U"]=float(np.mean(held)) if held else None
        for group in ("primary","secondary"):
            yes=count=sec=observed_sec=None
            if key[:3]==("native",1.,"raw") and d["k"] in thresholds["groups"][group]["steps"]:
                reached,count,sec=crossing(n,seconds,J,thresholds["groups"][group]["threshold"])
                yes=int(reached)
                _,_,observed_sec=crossing(n,seconds+col("evaluation_sec")+col("setup_sec"),J,
                                          thresholds["groups"][group]["threshold"])
            it.update({group+"_reached":yes,group+"_rm_labels":count,group+"_rm_train_sec":sec,
                       group+"_rm_setup_train_eval_sec":observed_sec})
        metrics.append(it)
    return data,metrics,thresholds


def summarize(data,metrics):
    out = []
    for (arm,bound,mode,horizon,ratio), group in data.items():
        if len(group)!=5 or not all({0,2}<=set(seeds) for seeds in group.values()):
            continue
        for k in [2,6,11]:
            if not all(k in group[s] for s in group):
                continue
            paired={}
            for seed,arms in group.items():
                records={m["k"]:m for m in metrics if (m["arm"],m["bound"],m["mode"],
                         m["horizon"],m["ratio"],m["seed"])==(arm,bound,mode,horizon,ratio,seed)}
                initial,target=records[0],records[k]
                pair_metrics=("J_final","J_untouched","gain","positive_replay","early_auc","J_32768",
                              "primary_rm_labels","primary_rm_train_sec","secondary_rm_labels",
                              "secondary_rm_train_sec","training_sec","wall_sec","tight_transfer",
                              "loose_transfer","saturation","vertex_rms","J_easy","J_hard",
                              "primary_rm_setup_train_eval_sec","secondary_rm_setup_train_eval_sec")
                for m in pair_metrics:
                    if target[m] is not None and initial[m] is not None:
                        paired.setdefault(m,[]).append(target[m]-initial[m])
                n0,y0,c0,_,_=arms[0]
                nk,yk,ck,_,_=arms[k]
                # Same CPU training seconds within each pair and its shared support.
                limit=min(c0[n0==16384][0],ck[nk==16384][0])
                grid=np.union1d(c0[c0<limit],ck[ck<limit])
                grid=np.union1d(grid,[0,limit])
                dy=np.interp(grid,ck,yk)-np.interp(grid,c0,y0)
                paired.setdefault("early_equal_seconds_auc",[]).append(np.trapezoid(dy,grid)/limit)
                dU=target["arm_U"]-initial["arm_U"]
                paired.setdefault("ceiling_change",[]).append(dU)
                paired.setdefault("shortfall_reduction_untouched",[]).append(
                    target["J_untouched"]-initial["J_untouched"]-dU)
            for m,x in paired.items():
                out.append(dict(arm=arm,bound=bound,mode=mode,horizon=horizon,ratio=ratio,
                                k=k,reference=0,metric=m,n_seeds=len(x),**interval(x)))
    return out


def plots(group,thresh):
    colors={0:"#294e76",2:"#b54a22",6:"#308568",11:"#784f8e"}
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    for k in colors:
        curves=[arms[k] for arms in group.values()]
        n=curves[0][0]
        yy=np.stack([item[1] for item in curves])
        base=float(curves[0][3][0]["base"])
        u=thresh["by_step"][str(k)]["ceiling"]
        for ax,var in zip(axes.flat[:3],[yy, yy-base, u-yy]):
            for y in var:
                ax.plot(n,y,color=colors[k],alpha=.17,lw=.7)
            ax.plot(n,var.mean(0),label=f"k={k}",color=colors[k],lw=2)
        grid=np.linspace(0,min(item[2][-1] for item in curves),100)
        ytime=np.array([np.interp(grid,item[2],item[1]) for item in curves])
        axes.flat[3].plot(grid,ytime.mean(0),color=colors[k],label=f"k={k}")
    axes[0,0].axhline(thresh["groups"]["primary"]["threshold"],ls=":",color="0.3",lw=1)
    for ax,title in zip(axes.flat,["Held-out joint success","Gain over unsteered",
                                   "Population oracle minus learned success","Held-out joint success"]):
        ax.set_ylabel(title)
        ax.grid(alpha=.18)
        ax.set_xlabel("Distinct training labels = training reward queries")
    axes[1,1].set_xlabel("Active CPU training seconds (one thread per job)")
    axes[0,0].legend(ncol=2,fontsize=8)
    fig.savefig(ROOT/"learning_curves.png",dpi=180)
    fig.savefig(ROOT/"learning_curves.pdf")
    plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.4),layout="constrained")
    for k,color in colors.items():
        curves=[arms[k] for arms in group.values()]
        n=curves[0][0]
        y=np.mean([c[1] for c in curves],axis=0)
        updates=np.maximum(n-1024,0)
        levels=20*np.minimum(n,1024)+(20-k)*(updates*257)
        axes[0].plot(updates,y,color=color,label=f"k={k}")
        axes[1].plot(levels/1e6,y,color=color)
        wall=[np.asarray([float(r["training_sec"])+float(r["evaluation_sec"])+float(r["setup_sec"])
                          for r in c[3]]) for c in curves]
        tm=np.linspace(max(z[0] for z in wall),min(z[-1] for z in wall),100)
        ym=np.mean([np.interp(tm,z,c[1]) for z,c in zip(wall,curves)],axis=0)
        axes[2].plot(tm,ym,color=color)
    for ax,xlab in zip(axes,["Optimizer iterations","Logical suffix levels (millions)",
                             "Setup + training + curve evaluation (s)"]):
        ax.set_xlabel(xlab)
        ax.set_ylabel("Held-out joint success")
        ax.grid(alpha=.18)
    axes[0].legend(ncol=2)
    fig.savefig(ROOT/"compute_curves.png",dpi=180)
    fig.savefig(ROOT/"compute_curves.pdf")
    plt.close(fig)


def variants(metrics):
    comparisons=[]
    by_key={(m["arm"],m["bound"],m["mode"],m["horizon"],m["ratio"],m["k"],m["seed"]):m
            for m in metrics}
    keys=sorted(set(key[:-1] for key in by_key))
    for key in keys:
        arm,bound,mode,horizon,ratio,k=key
        if (arm,bound,mode,horizon,ratio)==("native",1,"raw",32768,1):
            continue
        ref=("native",1.,"raw",32768,1,k)
        if not all((*key,s) in by_key and (*ref,s) in by_key for s in SEEDS["training"]):
            continue
        for metric in ("J_32768","J_untouched","early_auc","positive_replay","vertex_rms",
                       "own_shortfall","training_sec"):
            diffs=[by_key[*key,s][metric]-by_key[*ref,s][metric] for s in SEEDS["training"]]
            comparisons.append(dict(arm=arm,bound=bound,mode=mode,horizon=horizon,ratio=ratio,
                                    k=k,metric=metric,**interval(diffs)))
    return comparisons


def full_summaries(metrics):
    groups={}
    for m in metrics:
        key=tuple(m[f] for f in ("arm","bound","mode","horizon","ratio","k"))
        groups.setdefault(key,[]).append(m)
    out=[]
    for key,items in sorted(groups.items()):
        if len(items)!=5:
            continue
        for measure in ("J_untouched","gain","own_shortfall","early_auc","primary_rm_labels",
                        "secondary_rm_labels","primary_reached","secondary_reached","positive_replay",
                        "training_sec","wall_sec","tight_transfer","loose_transfer","vertex_rms","saturation",
                        "J_easy","J_hard"):
            if any(it[measure] is None for it in items):
                continue
            vals=np.asarray([it[measure] for it in items])
            out.append(dict(zip(("arm","bound","mode","horizon","ratio","k"),key)) |
                       dict(measure=measure,n_seeds=5,mean=vals.mean(),sd=vals.std(ddof=1),
                            minimum=vals.min(),maximum=vals.max()))
    return out


def primary_pairs_plot(metrics):
    raw=[m for m in metrics if (m["arm"],m["bound"],m["mode"],m["horizon"],m["ratio"])==
         ("native",1.,"raw",32768,1)]
    if len(raw)!=20:
        return
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for ax,metric,ylabel in zip(axes[:2],["early_auc","primary_rm_labels"],
                                ["Normalized early AUC","Restricted labels to threshold"]):
        by_key={(r["seed"],r["k"]):r[metric] for r in raw}
        for s in SEEDS["training"]:
            ax.plot([0,1],[by_key[s,0],by_key[s,2]],marker="o",alpha=.7,lw=1.6)
        ax.set_xticks([0,1],["Initial (0)","Early (2)"])
        ax.set_xlim(-.2,1.2)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y",alpha=.2)
    ax=axes[2]
    for i,k in enumerate((0,2,6,11)):
        jobs=[r for r in raw if r["k"]==k]
        ax.scatter(np.linspace(i-.10,i+.10,5),[j["J_untouched"] for j in jobs],
                   color="#294e76",s=20,label="Trained seeds" if i==0 else None)
        ax.plot([i-.24,i+.24],[jobs[0]["arm_U"]]*2,color="#b54a22",lw=2,
                label="Exact ceiling" if i==0 else None)
    ax.set_xticks(range(4),["0","2","6","11"])
    ax.set_xlabel("Intervention step")
    ax.set_ylabel("Untouched final success")
    ax.legend(fontsize=8)
    fig.savefig(ROOT/"paired_seed_outcomes.png",dpi=180)
    fig.savefig(ROOT/"paired_seed_outcomes.pdf")
    plt.close(fig)


def sensitivity_plot(data):
    families=[("native",1.,"raw",32768,1),("native",1.,"raw",65536,2),
              ("physical",.25,"raw",32768,1),("physical",.5,"raw",32768,1)]
    if not all(len(data.get(key,{}))==5 and all(0 in g and 2 in g for g in data[key].values())
               for key in families):
        return
    fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
    for ax,key,title in zip(axes.flat,families,["Native unit box","Doubled horizon and updates per chunk",
                                                "Physical displacement box, H=.25",
                                                "Physical displacement box, H=.50"]):
        group=data[key]
        for k,color in ((0,"#294e76"),(2,"#b54a22")):
            n=next(iter(group.values()))[k][0]
            ys=np.array([g[k][1] for g in group.values()])
            for y in ys:
                ax.plot(n,y,color=color,alpha=.22,lw=.7)
            ax.plot(n,ys.mean(0),color=color,label=f"k={k}")
        ax.set_title(title)
        ax.set_xlabel("Labeled chunks")
        ax.set_ylabel("Held-out success")
        ax.grid(alpha=.18)
    axes[0,0].legend()
    fig.savefig(ROOT/"sensitivity_curves.png",dpi=180)
    fig.savefig(ROOT/"sensitivity_curves.pdf")
    plt.close(fig)


if __name__=="__main__":
    data,rows,thresh=load_data()
    save("per_seed.csv",rows)
    save("paired_contrasts.csv",summarize(data,rows))
    save("sensitivity_contrasts.csv",variants(rows))
    save("group_summaries.csv",full_summaries(rows))
    primary_pairs_plot(rows)
    sensitivity_plot(data)
    primary=data.get(("native",1.,"raw",32768,1),{})
    if len(primary)==5 and all(len(g)==4 for g in primary.values()):
        plots(primary,thresh)
