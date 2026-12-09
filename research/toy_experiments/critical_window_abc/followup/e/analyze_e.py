"""E4 complete-cohort analysis. Original raw manifests are only read."""
import ast
import itertools
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t
from ecoordinates import E,C,SEEDS,selected,read,write

HORIZON=32768
WARM=1024
BATCH=256


def rate(cells,sub):
    a=np.asarray(cells).reshape(2,2,2)
    return float(a.mean() if sub=="all" else a[:,0].mean())


def interval(x):
    x=np.array(x)
    center=x.mean()
    se=x.std(ddof=1)/np.sqrt(len(x))
    signed=np.array(list(itertools.product((-1,1),repeat=len(x))))@x/len(x)
    return dict(mean=center,lower=center-t.ppf(.975,len(x)-1)*se,
                upper=center+t.ppf(.975,len(x)-1)*se,sd=x.std(ddof=1),
                signflip_p=np.mean(abs(signed)>=abs(center)-1e-14))


def read_cell(k,s,rep):
    path=(C if rep=="raw" else E)/"runs"/f"cpu_k{k}_s{s}_native1_raw_n32768_u1"
    f=json.loads((path/"final.json").read_text())
    assert f["torch"].startswith("2.12.1") and f["warm"]==WARM and f["threads"]==1
    if rep=="prefix":
        assert f["representation"]=="prefix_replaces_z"
    return f,read(path/"curve.csv")


def main():
    kstar=selected()
    gates=json.loads((E/"thresholds.json").read_text())
    diag=read(E/"representation.csv")
    by,curves={},[]
    for seed,k,rep in itertools.product(SEEDS["training"],(0,kstar),("raw","prefix")):
        fit,rows=read_cell(k,seed,rep)
        for sub in ("all","easy"):
            gate=gates["groups"][sub]
            threshold=gate["threshold"]
            U=float(diag[k]["oracle_"+sub])
            anchor=next(x for x in gates["cells"] if x["k"]==k and x["rep"]==rep)["base"][sub]
            values=[]
            for r in rows:
                n=int(r["n"])
                J=rate(ast.literal_eval(r["by_task"]),sub)
                assert int(r["reward_queries"])==n and int(r["updates"])==max(n-WARM,0)
                curves.append(dict(k=k,rep=rep,seed=seed,stratum=sub,n=n,J=J,U=U,
                                   gap=U-J,normalized_shortfall=1-J/U))
                values.append(J)
            n=np.array([int(r["n"]) for r in rows])
            J=np.array(values)
            assert np.array_equal(n,np.arange(0,HORIZON+1,WARM))
            over=J>threshold
            hits=np.flatnonzero(over[:-1]&over[1:]) if gate["valid"] else []
            ix=int(hits[0]) if len(hits) else len(rows)-1
            row=rows[ix]; count=int(n[ix]); updates=int(row["updates"])
            # Count effective K-step policy levels (not actual vectorized Python calls).
            # Within-run sampler and representation prefix evaluations for the training bank
            # happen upfront; curve/final-bank costs are separately logged by the original loop.
            suffix=(20-k)*(1+BATCH)*updates
            pre=HORIZON*k
            rep_pre=HORIZON*kstar if rep=="prefix" else 0
            warm_levels=20*min(count,WARM)
            early=n<=16384
            jf=rate(fit["untouched"]["by_task"],sub)
            by[seed,k,rep,sub]=dict(seed=seed,k=k,rep=rep,stratum=sub,U=U,unsteered_anchor=anchor,
                normalized_auc_full=np.trapezoid(J,n)/HORIZON,normalized_auc_early=np.trapezoid(J[early],n[early])/16384,
                time_averaged_normalized_shortfall=np.trapezoid(1-J/U,n)/HORIZON,
                J_final=jf,shortfall=U-jf,normalized_shortfall=1-jf/U,
                normalized_excess_shortfall=(U-jf)/(U-anchor),threshold=threshold,
                reached=int(bool(len(hits))),restricted_labels=count,restricted_updates=updates,
                restricted_train_seconds=float(row["training_sec"]),
                restricted_setup_train_eval_seconds=sum(float(row[m]) for m in ("setup_sec","training_sec","evaluation_sec")),
                restricted_train_suffix_levels=suffix,restricted_train_warm_levels=warm_levels,
                prepaid_training_action_prefix_levels=pre,prepaid_training_feature_prefix_levels=rep_pre,
                restricted_charged_training_levels=pre+rep_pre+warm_levels+suffix,
                final_training_labels=HORIZON,final_updates=HORIZON-WARM,final_training_seconds=fit["training_sec"],
                final_wall_through_last_checkpoint=fit["wall_sec"])
    write(E/"per_seed.csv",list(by.values()))
    write(E/"curves.csv",curves)
    outcomes=("normalized_auc_full","normalized_auc_early","time_averaged_normalized_shortfall","J_final","shortfall","normalized_shortfall",
              "normalized_excess_shortfall","reached","restricted_labels","restricted_updates",
              "restricted_train_seconds","restricted_setup_train_eval_seconds","restricted_charged_training_levels")
    groups,contrasts=[],[]
    for sub in ("all","easy"):
        for metric in outcomes:
            def obs(k,rep):
                return np.array([by[s,k,rep,sub][metric] for s in SEEDS["training"]])
            for k,rep in itertools.product((0,kstar),("raw","prefix")):
                x=obs(k,rep)
                groups.append(dict(stratum=sub,k=k,rep=rep,metric=metric,**interval(x)))
            d0=obs(0,"prefix")-obs(0,"raw")
            d1=obs(kstar,"prefix")-obs(kstar,"raw")
            for name,x in (("prefix_minus_raw_at_0",d0),("prefix_minus_raw_at_intermediate",d1),
                ("intermediate_minus_initial_raw",obs(kstar,"raw")-obs(0,"raw")),
                ("intermediate_minus_initial_prefix",obs(kstar,"prefix")-obs(0,"prefix")),
                ("representation_by_actuation_interaction",d1-d0)):
                contrasts.append(dict(stratum=sub,contrast=name,metric=metric,n=len(x),**interval(x)))
    write(E/"summary.csv",groups)
    write(E/"contrasts.csv",contrasts)
    fig,ax=plt.subplots(1,3,figsize=(12,3.6),constrained_layout=True)
    levels=np.arange(20)
    ax[0].plot(levels,[float(r["prefix_rms"]) for r in diag],color="#522a82",label="Prefix RMS")
    ax[0].set(xlabel="Denoising step",ylabel="RMS in coefficient units",title="Prefix development")
    ax0=ax[0].twinx()
    ax0.plot(levels,[float(r["safe_reversal"]) for r in diag],color="#427b75",label="Safe reversal")
    ax0.set(ylabel="Safe reversal authority",ylim=(-.04,1.04))
    ax[0].axvline(kstar,linestyle=":",color="0.5")
    ax[0].legend(loc="upper left",frameon=False,fontsize=8)
    ax0.legend(loc="center right",frameon=False,fontsize=8)
    for a,sub in zip(ax[1:],("all","easy")):
        for k,rep in itertools.product((0,kstar),("raw","prefix")):
            arr=np.array([[r["J"] for r in curves if r["seed"]==s and r["k"]==k and r["rep"]==rep and r["stratum"]==sub]
                          for s in SEEDS["training"]])
            color="#5946a5" if k else "#c46f1e"
            a.plot(n/1024,arr.mean(0),"-" if rep=="raw" else "--",color=color,label=f"k{k} {rep}")
        a.axhline(gates["groups"][sub]["threshold"],color=".45",linestyle=":",label="Common threshold")
        a.set(title="All targets" if sub=="all" else "Easy targets: comparable ceiling",
              xlabel="Training labels (x1024)",ylabel="Mean success",ylim=(-.02,.60 if sub=="all" else 1.04))
        a.legend(frameon=False,fontsize=7)
    for fmt in ("pdf","png"):
        fig.savefig(E/f"learnability.{fmt}",dpi=170)
    plt.close(fig)


if __name__=="__main__":
    main()
