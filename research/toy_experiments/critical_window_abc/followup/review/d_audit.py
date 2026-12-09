"""Independent coverage, reward, and prediction verification for each D controlled fit."""
from pathlib import Path
import ast,csv,itertools,json
import numpy as np
from scipy.stats import t
import torch
from base_audit import levels,contexts,prefix
from factorial_audit import actor,obs_for,suffix_cut,read
from critic_audit import coefficients
HERE=Path(__file__).resolve().parent;ABC=HERE.parents[1];D=HERE.parent/"d"
def predictions(weights,obs):
    aa=levels(); k=6
    z=obs[:,-2:].astype(float)
    cr=prefix(z[:,0],k,aa)[1]
    je=np.sqrt(aa[:-1]*aa[1:])+np.sqrt((1-aa[:-1])*(1-aa[1:]))
    ce=np.sqrt(aa[k]*aa[k-1])*np.prod(je[:k-1])*z[:,1]
    cmd=actor(weights,obs).astype(float)
    rad=np.sqrt(1-aa[k])
    side=obs[:,0]; g=obs[:,1]*.25
    t=suffix_cut(aa,k,.25,.35)
    r=(side*(cr+rad*cmd[:,0])>t)
    ep=np.abs(.25*je[k:].prod()*(ce+rad*cmd[:,1])-g)<=.05
    endlo=.25*je[k:].prod()*(ce-rad);endhi=.25*je[k:].prod()*(ce+rad)
    feas=(side*cr+rad>t)&(endlo<=g+.05)&(endhi>=g-.05)
    return r&ep,feas
def main():
    ea=np.random.default_rng(2243400).standard_normal((32768,2)).astype("f")
    held,_,g=obs_for(ea,(.1,.3),.25,.35,.05)
    prior,_,_=obs_for(np.random.default_rng(2243221).standard_normal((32768,2)).astype("f"),(.1,.3),.25,.35,.05)
    out=[]; worst=0.;collection_checks=draw_checks=0;directed_actions=0;directed_deviation=0.
    published_collection={(int(x["seed"]),x["cell"],x["target"],x["source"]):x for x in read(D/"collection.csv")}
    published_draws={(int(x["seed"]),x["cell"],x["target"],x["source"],x["consumer"]):x for x in read(D/"replay_draws.csv")}
    for seed in range(2243200,2243205):
        side,go,z=contexts(seed);N=32768;side=side[:N];go=go[:N];z=z[:N].astype("f")
        tr=np.column_stack([side,go/.25,np.ones((N,3)),z]).astype("f")
        hard=np.abs(go)>.2;on=np.arange(N)>=1024
        rng=np.random.default_rng(np.random.SeedSequence([seed,3401]));coin=rng.random(N)
        directed_ix=on&hard&(coin<.25)
        signs=np.column_stack((side[directed_ix],np.sign(go[directed_ix])))
        directed_w=(rng.uniform(.75,1,(int(directed_ix.sum()),2)).astype("f")*signs).astype("f")
        expected_directed=coefficients(tr[directed_ix],directed_w[:,None])[:,0]
        for cell in ("baseline","corner","enriched","both"):
            run=(ABC/"experiment_c/runs"/f"cpu_k6_s{seed}_native1_raw_n32768_u1" if cell=="baseline" else D/"runs"/f"s{seed}_{cell}")
            if not (run/"final.json").exists():continue
            d=torch.load(run/"latest.pt",map_location="cpu",weights_only=True)
            assert d["n"]==N and d["learner"]["updates"]==31744
            w={name:p.numpy() for name,p in d["learner"]["actor"].items()}
            a=d["actions"].numpy();y=d["rewards"].numpy().astype(bool)
            assert np.array_equal((.6*a[:,0]*side>.35)&(np.abs(.25*a[:,1]-go)<=.05),y)
            src=np.ones(N,dtype=int);src[~on]=0
            if cell in ("corner","both"):src[on&hard&(coin<.25)]=2
            if cell!="baseline":
                assert np.array_equal(d["source"].numpy(),src)
                v=d["visits"].numpy()
                assert np.all(v.sum(1)==31744*256)
                if cell in ("corner","both"):
                    directed_deviation=max(directed_deviation,np.abs(a[directed_ix]-expected_directed).max())
                    directed_actions+=sum(directed_ix)
            for name,mask in (("easy",~hard),("hard",hard)):
                for source,mask2 in (("all",np.ones(N,bool)),("warm",src==0),("actor",src==1),("directed",src==2)):
                    take=mask&mask2; ids=np.flatnonzero(take&y); key=(seed,cell,name,source)
                    if key in published_collection:
                        rc=published_collection[key]
                        assert int(rc["collected"])==take.sum() and int(rc["positive"])==len(ids)
                        assert int(rc["first_positive_label"] or 0)==(ids[0]+1 if len(ids) else 0)
                        collection_checks+=1
                    if cell=="baseline":continue
                    for arr,consumer in zip(v,("qa","actor","distill")):
                        if (*key,consumer) not in published_draws:continue
                        rd=published_draws[*key,consumer]
                        measures=(arr[take].sum(),arr[take&y].sum(),np.sum(take&y&(arr>0)),np.sum(take&(arr>0)))
                        names=("draws","positive_draws","unique_positive_rows","unique_rows")
                        assert all(int(rd[n])==val for n,val in zip(names,measures))
                        draw_checks+=1
            h,feasible=predictions(w,held)
            p,_=predictions(w,prior)
            om_hard=p[np.abs(g)>.2].mean();om_easy=p[np.abs(g)<.2].mean()
            training_h,_=predictions(w,tr)
            nh=h[np.abs(g)>.2].mean();ne=h[np.abs(g)<.2].mean()
            if cell!="baseline":
                old=json.loads((run/"final.json").read_text())
                worst=max(worst,abs(old["final"]["new"]["easy"]-ne),abs(old["final"]["new"]["hard"]-nh),
                          abs(old["final"]["original"]["easy"]-om_easy),abs(old["final"]["original"]["hard"]-om_hard))
                assert sum(src==2)==old["corner_proposals"] and old["training_labels"]==N
            take=hard&on&y
            row=dict(seed=seed,cell=cell,labels=N,easy=ne,hard=nh,all=h.mean(),orig_hard=om_hard,orig_easy=om_easy,
                     orig_all=p.mean(),hard_online=int((hard&on).sum()),hard_pos=int(take.sum()),
                     recall_n=int(take.sum()),recall_hits=int((take&training_h).sum()),fresh_feasible_hard=int((feasible&(np.abs(g)>.2)).sum()),
                     corner_evaluated=int((src==2).sum()),corner_hard_pos=int((y&(src==2)).sum()))
            if cell!="baseline":
                for ci,consumer in enumerate(("qa","actor","distill")):
                    row[consumer+"_hard_pos_draws"]=int(v[ci,hard&y].sum());row[consumer+"_hard_draws"]=int(v[ci,hard].sum())
            out.append(row)
    with (HERE/"d_audit_by_seed.csv").open("w",newline="") as f:
        cols=list(dict.fromkeys(k for row in out for k in row));w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(out)
    stats={}
    for label,contrast in {"corner-baseline":{"corner":1,"baseline":-1},"enriched-baseline":{"enriched":1,"baseline":-1},
                           "both-corner":{"both":1,"corner":-1},"both-enriched":{"both":1,"enriched":-1},
                           "interaction":{"both":1,"baseline":1,"corner":-1,"enriched":-1}}.items():
        for metric in ("hard","easy","all","orig_hard","orig_easy","orig_all","hard_pos"):
            xy={(r["seed"],r["cell"]):r[metric] for r in out}
            if all((s,c) in xy for s in range(2243200,2243205) for c in contrast):
                delta=np.array([sum(xy[s,c]*factor for c,factor in contrast.items()) for s in range(2243200,2243205)])
                half=t.ppf(.975,4)*delta.std(ddof=1)/np.sqrt(5)
                stats[label+" "+metric]=dict(mean=delta.mean(),lo=delta.mean()-half,hi=delta.mean()+half)
    cmp=0;max_stat_error=0.
    if len(out)==20 and (D/"factorial_contrasts.csv").exists():
        U={"hard":.20492521525529409,"easy":.9911829875759554,"all":.5980541014156247}
        metrics={}
        for x in out:
            seed=x["seed"];cell=x["cell"]
            root=(ABC/"experiment_c/runs"/f"cpu_k6_s{seed}_native1_raw_n32768_u1" if cell=="baseline" else D/"runs"/f"s{seed}_{cell}")
            curve=read(root/"curve.csv")[:17]
            for label,target in (("J","all"),("easy","easy"),("hard","hard")):
                if cell=="baseline" and label!="J":
                    cols=[0,1,4,5] if label=="easy" else [2,3,6,7]
                    y=np.array([np.array(ast.literal_eval(rr["by_task"]))[cols].mean() for rr in curve])
                else:y=np.array([float(rr[label]) for rr in curve])
                avg=(y[:-1]+y[1:])/2
                metrics[seed,cell,label]={"original":x["orig_"+target],"new":x[target],"shortfall":U[target]-x[target],
                                          "relative_shortfall":1-x[target]/U[target],"auc_16384":avg.mean(),"auc_15360_updates":avg[1:].mean()}
        for rr in read(D/"factorial_contrasts.csv"):
            delta=[]
            for seed in range(2243200,2243205):
                a,b,c,d=[metrics[seed,cell,rr["target"]][rr["metric"]] for cell in ("baseline","corner","enriched","both")]
                delta.append({"corner_minus_baseline":b-a,"enriched_minus_baseline":c-a,"both_minus_baseline":d-a,
                              "corner_at_enriched":d-c,"enriched_at_corner":d-b,"interaction":d-c-b+a,
                              "collection_main":(b-a+d-c)/2,"replay_main":(c-a+d-b)/2}[rr["contrast"]])
            v=np.array(delta);m=v.mean();half=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5)
            p=np.mean([abs(v@np.array(s)/5)>=abs(m)-1e-13 for s in itertools.product((-1,1),repeat=5)])
            for name,vv in (("mean",m),("lo",m-half),("hi",m+half),("signflip_p",p)):max_stat_error=max(max_stat_error,abs(float(rr[name])-vv))
            cmp+=1
    report=dict(fits=len(out),rescored_labels=N*len(out),original_actor_recall_baseline_hits=sum(x["recall_hits"] for x in out if x["cell"]=="baseline"),
                maximum_new_bank_metric_error=worst,collection_rows_checked=collection_checks,
                controlled_replay_draw_rows_checked=draw_checks,paired_contrasts_compared=cmp,
                maximum_paired_statistic_error=max_stat_error,independent_directed_checks=int(directed_actions),
                maximum_directed_coefficient_difference=directed_deviation,contrasts=stats)
    (HERE/"d_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["fits"],report["rescored_labels"],report["original_actor_recall_baseline_hits"],worst)
    assert worst<=1/16384 and max_stat_error<1e-4 and directed_deviation<1e-6
if __name__=="__main__":main()
