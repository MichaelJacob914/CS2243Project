"""Paired D estimands on five policy seeds. Banks and minibatches are not replicates."""
import ast
import json
import numpy as np
import torch
from study_d import (CELLS,HERE,REFERENCE,SEEDS,WARM,Decoder,Learner,configure,evaluate,
                     location,make_contexts,write_rows,ci,read)
from controlled import split_metrics
from probes import bounds

U={"easy":.9911829875759554,"hard":.20492521525529409,"J":.5980541014156247}
COLORS=("#506885","#b36522","#409477","#995e9c")
CONTRAST={
    "corner_minus_baseline":(-1,1,0,0), "enriched_minus_baseline":(-1,0,1,0),
    "both_minus_baseline":(-1,0,0,1),"corner_at_enriched":(0,0,-1,1),
    "enriched_at_corner":(0,-1,0,1),"interaction":(1,-1,-1,1),
    "collection_main":(-.5,.5,-.5,.5),"replay_main":(-.5,-.5,.5,.5)}


def curves(seed,cell):
    rows=read(location(seed,cell)/"curve.csv")
    n=np.array([int(r["n"]) for r in rows])
    time=np.array([float(r["training_sec"]) for r in rows])
    assert len(n)==33 and n[-1]==32768
    result=dict(n=n,seconds=time,updates=np.maximum(n-WARM,0))
    for target in ("J","easy","hard"):
        vals=[]
        for row in rows:
            if cell=="baseline" and target!="J":
                by=np.asarray(ast.literal_eval(row["by_task"])).reshape(2,2,2)
                val=by[:,0 if target=="easy" else 1].mean()
            else:
                val=float(row[target])
            vals.append(val)
        result[target]=np.asarray(vals)
    return result


def aggregate():
    configure(REFERENCE)
    bank=make_contexts(REFERENCE,4096,balanced=True)
    dec=Decoder(6,"cpu")
    pre=dec.prepare(bank)
    _,_,_,feasible=bounds(dec,bank,pre)
    hard=bank[:,1].abs()>.8
    bank_u={"J":feasible.float().mean().item(),"hard":feasible[hard].float().mean().item(),
            "easy":feasible[~hard].float().mean().item()}
    rows=[]
    all_curves={}
    for seed in SEEDS["training"]:
        for cell in CELLS:
            path=location(seed,cell)
            if not (path/"final.json").exists():
                continue
            d=json.loads((path/"final.json").read_text())
            st=torch.load(path/"latest.pt",weights_only=True)
            assert st["n"]==32768 and st["learner"]["updates"]==31744
            if cell=="baseline":
                original=split_metrics(d["untouched"])
                proposals=0
            else:
                original=d["final"]["original"]
                proposals=d["corner_proposals"]
            model=Learner("cpu")
            model.restore(st["learner"])
            new=split_metrics(evaluate(model,dec,bank,pre,bank))
            if cell!="baseline":
                assert new==d["final"]["new"]
            cur=curves(seed,cell)
            all_curves[seed,cell]=cur
            n=cur["n"]
            early=n<=16384
            for target in ("J","easy","hard"):
                row=dict(seed=seed,cell=cell,target=target,U=U[target],original=original[target],
                         new=new[target],shortfall=U[target]-new[target],
                         bank_U=bank_u[target],bank_shortfall=bank_u[target]-new[target],
                         relative_shortfall=1-new[target]/U[target],
                         auc_16384=np.trapezoid(cur[target][early],n[early])/16384,
                         auc_15360_updates=np.trapezoid(cur[target][early],cur["updates"][early])/15360,
                         n_labels=n[-1],updates=cur["updates"][-1],training_sec=cur["seconds"][-1],
                         policy_proposals=31744,extra_corner_proposals=proposals,
                         training_suffixes=32768,distill_proposals=31744*256)
                rows.append(row)
    write_rows(HERE/"per_seed.csv",rows)
    effects=[]
    for target in ("J","easy","hard"):
        lookup={(r["seed"],r["cell"]):r for r in rows if r["target"]==target}
        if len(lookup)!=20:
            continue
        for metric in ("original","new","shortfall","relative_shortfall","auc_16384","auc_15360_updates"):
            mat=np.array([[lookup[s,c][metric] for c in CELLS] for s in SEEDS["training"]])
            for key,weights in CONTRAST.items():
                effects.append(dict(target=target,metric=metric,contrast=key,**ci(mat@weights)))
    write_rows(HERE/"factorial_contrasts.csv",effects)
    return rows,all_curves


def plots(curves_by):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for cell,color in zip(CELLS,COLORS):
        curves=[curves_by[seed,cell] for seed in SEEDS["training"]]
        for ax,target in zip(axes,("hard","easy","J")):
            yy=np.asarray([q[target] for q in curves])
            for y in yy:
                ax.plot(curves[0]["n"],100*y,lw=.6,alpha=.19,color=color)
            ax.plot(curves[0]["n"],100*yy.mean(0),label=cell,color=color,lw=1.8)
            if cell=="baseline":
                ax.axhline(100*U[target],ls=":",color=".45",lw=.7)
            ax.set_xlabel("Training labels")
            ax.set_ylabel(f"{target} success (%)" if target!="J" else "Joint success (%)")
            ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"learning.{ext}",dpi=180)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(8,3.2),layout="constrained")
    for cell,color in zip(CELLS,COLORS):
        group=[curves_by[s,cell] for s in SEEDS["training"]]
        y=np.array([g["hard"] for g in group])
        axes[0].plot(group[0]["updates"],100*y.mean(0),color=color,label=cell)
        z=np.linspace(0,min(g["seconds"][-1] for g in group),120)
        yy=np.array([np.interp(z,g["seconds"],g["hard"]) for g in group])
        axes[1].plot(z,100*yy.mean(0),color=color)
    for ax,label in zip(axes,("Updates per learner component","Active training wall seconds")):
        ax.set_xlabel(label)
        ax.set_ylabel("Hard-target success (%)")
        ax.grid(alpha=.15)
    axes[0].legend(fontsize=8)
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"learning_cost.{ext}",dpi=180)
    plt.close(fig)


def summarize_diagnostics():
    metrics=("feasible","exact_good_volume","actor_J","stochastic_actor_J","actor_feasible_rate",
             "qa_uniform_brier","qw_uniform_brier","qa_case_rank_err","qw_case_rank_err",
             "qa_case_pos_score","qw_case_pos_score","qa_case_neg_score","qw_case_neg_score",
             "grad_to_good_cos","grad_positive_cos","actor_coordinate_saturation",
             "route_towards_good_grad_rate","endpoint_towards_good_grad_rate",
             "route_mean_abs_gradient","endpoint_mean_abs_gradient",
             "route_wrong_boundary_given_need","endpoint_wrong_boundary_given_need")
    probes=read(HERE/"probes.csv")
    summaries=[]
    for cell in CELLS:
        for target in ("easy","hard"):
            rows=[r for r in probes if r["cell"]==cell and r["target"]==target]
            if len(rows)!=5:
                continue
            for metric in metrics:
                vals=np.asarray([float(r[metric]) for r in rows if r[metric]!=""])
                if len(vals):
                    summaries.append(dict(cell=cell,target=target,metric=metric,n_seed_values=len(vals),
                                          mean=vals.mean(),minimum=vals.min(),maximum=vals.max()))
    write_rows(HERE/"probe_summary.csv",summaries)
    if not (HERE/"actor_probe.csv").exists():
        return
    offline=read(HERE/"actor_probe.csv")
    contrasts=[]
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3.8),layout="constrained")
    for ax,measure in zip(axes,("hard","easy","J")):
        effects=[]
        for s in SEEDS["training"]:
            x={r["arm"]:r for r in offline if int(r["seed"])==s}
            start=float(x["frozen_q"]["before_"+measure])
            assert start==float(x["geometry"]["before_"+measure])
            q=float(x["frozen_q"]["after_"+measure])
            geom=float(x["geometry"]["after_"+measure])
            effects.append([q-start,geom-start,geom-q])
            ax.plot([0,1,2],100*np.array([start,q,geom]),"o-",lw=1,alpha=.7)
        for name,vals in zip(("frozen_q_minus_start","geometry_minus_start","geometry_minus_frozen_q"),
                             np.asarray(effects).T):
            contrasts.append(dict(target=measure,contrast=name,**ci(vals)))
        ax.axhline(100*U[measure],ls=":",color=".45",lw=.7)
        ax.set_xticks([0,1,2],["Start","Frozen QW","Privileged"])
        ax.set_ylabel(f"{measure} success (%)")
        ax.grid(alpha=.18)
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"actor_counterfactual.{ext}",dpi=180)
    plt.close(fig)
    write_rows(HERE/"actor_probe_contrasts.csv",contrasts)


def exposure_plot(rows):
    import matplotlib.pyplot as plt
    if not (HERE/"replay_draws.csv").exists():
        return
    acq=read(HERE/"collection.csv")
    visits=read(HERE/"replay_draws.csv")
    pairs={(r["seed"],r["cell"]):r for r in acq if r["source"]=="all" and r["target"]=="hard"}
    qdraw={(r["seed"],r["cell"]):r for r in visits if r["source"]=="all" and r["target"]=="hard"
           and r["consumer"]=="qa"}
    if len(qdraw)!=20:
        return
    fig,axes=plt.subplots(1,3,figsize=(12,3.5),layout="constrained")
    for i,(cell,color) in enumerate(zip(CELLS,COLORS)):
        coords=np.linspace(i-.13,i+.13,5)
        a=[pairs[str(s),cell] for s in SEEDS["training"]]
        v=[qdraw[str(s),cell] for s in SEEDS["training"]]
        rs=[r for r in rows if r["cell"]==cell and r["target"]=="hard"]
        ys=([int(r["positive"]) for r in a],[100*int(r["positive_draws"])/int(r["draws"]) for r in v],
            [100*r["new"] for r in rs])
        for ax,values in zip(axes,ys):
            ax.scatter(coords,values,c=color,s=24)
            ax.plot([i-.22,i+.22],[np.mean(values)]*2,color=color,lw=2.5)
    for ax,label in zip(axes,("Distinct collected hard positives","QA hard draws with positive label (%)",
                             "Final hard-target success (%)")):
        ax.set_xticks(range(4),["Base","Corner","Priority","Both"])
        ax.set_ylabel(label)
        ax.grid(axis="y",alpha=.17)
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"exposure.{ext}",dpi=180)
    plt.close(fig)


def budgets():
    # Primary rewards, privileged labels, frozen-network predictions and
    # held-out scores are different currencies; do not sum them as RL samples.
    rows=[]
    for cell in CELLS:
        data=[json.loads((location(s,cell)/"final.json").read_text()) for s in SEEDS["training"]]
        reused=cell=="baseline"
        rows.append(dict(stage="D2",arm=cell,fits=5,reused=reused,training_labels=5*32768,
                         fresh_training_labels=0 if reused else 5*32768,actor_updates=5*31744,
                         qa_updates=5*31744,qw_updates=5*31744,alpha_updates=5*31744,
                         online_actor_proposals=5*31744,extra_corner_proposals=0 if reused else
                         sum(x["corner_proposals"] for x in data),distill_commands=5*31744*256,
                         frozen_q_training_scores=0,smooth_privileged_training_scores=0,oracle_targets=0,
                         curve_eval_scores=5*33*2*32768,final_eval_scores=5*4*32768,
                         seconds=sum(x["wall_sec"] if reused else x["seconds"] for x in data)))
    for file,stage in (("actor_probe.csv","D3"),("posthoc.csv","D3 post-hoc")):
        if not (HERE/file).exists():
            continue
        data=read(HERE/file)
        for arm in sorted(set(x["arm"] for x in data)):
            chosen=[r for r in data if r["arm"]==arm]
            rows.append(dict(stage=stage,arm=arm,fits=len(chosen),reused=False,training_labels=0,
                fresh_training_labels=0,actor_updates=2048*len(chosen),qa_updates=0,qw_updates=0,alpha_updates=0,
                online_actor_proposals=0,extra_corner_proposals=0,distill_commands=0,
                frozen_q_training_scores=0 if arm=="geometry" else len(chosen)*2048*256,
                smooth_privileged_training_scores=len(chosen)*2048*256 if arm=="geometry" else 0,
                oracle_targets=0,curve_eval_scores=0,final_eval_scores=2*32768*len(chosen),
                seconds=sum(float(x["seconds"]) for x in chosen)))
    if (HERE/"witness.csv").exists():
        rows.append(dict(stage="D3 witness",arm="supervised replication",fits=1,reused=False,
                         training_labels=0,fresh_training_labels=0,actor_updates=2048,qa_updates=0,
                         qw_updates=0,alpha_updates=0,online_actor_proposals=0,extra_corner_proposals=0,
                         distill_commands=0,frozen_q_training_scores=0,smooth_privileged_training_scores=0,
                         oracle_targets=32768,curve_eval_scores=0,final_eval_scores=2*32768,
                         seconds=json.loads((HERE/"witness_timing.json").read_text())["seconds"]))
    write_rows(HERE/"budgets.csv",rows)


if __name__=="__main__":
    rows,cc=aggregate()
    if len(rows)==60:
        plots(cc)
        exposure_plot(rows)
        budgets()
    summarize_diagnostics()
