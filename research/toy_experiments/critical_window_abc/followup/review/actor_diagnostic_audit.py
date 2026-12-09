"""Reexecute the frozen-Q, smooth privileged, and supervised diagnostic actors."""
from factorial_audit import ABC,FOLLOW,HERE,obs_for,read
from d_audit import predictions
from scipy.stats import t
import json
import numpy as np
import torch

def unpack(path,nested=False):
    state=torch.load(path,map_location="cpu",weights_only=True)
    state=state["learner"]["actor"] if nested else state
    return {n:v.numpy() for n,v in state.items()}

def evaluate(w,seed):
    z=np.random.default_rng(seed).standard_normal((32768,2)).astype("f")
    x,_,goal=obs_for(z,(.10,.30),.25,.35,.05)
    outcome,_=predictions(w,x)
    return dict(easy=outcome[abs(goal)<.2].mean(),hard=outcome[abs(goal)>.2].mean(),J=outcome.mean())

def main():
    d=FOLLOW/"d"; rows=read(d/"actor_probe.csv"); err=0.; saved={}
    for r in rows:
        seed=int(r["seed"]); arm=r["arm"]
        before=evaluate(unpack(ABC/"experiment_c/runs"/f"cpu_k6_s{seed}_native1_raw_n32768_u1/latest.pt",True),2243400)
        after=evaluate(unpack(d/"actor_probe"/f"{seed}_{arm}.pt"),2243400)
        assert int(r["updates"])==2048 and int(r["state_draws"])==2048*256
        for tag,val in (("before_",before),("after_",after)):
            for k,v in val.items():err=max(err,abs(float(r[tag+k])-v))
        saved[seed,arm,"after"]=after; saved[seed,arm,"before"]=before
    stats={}
    for target in ("easy","hard","J"):
        for label in ("geometry_minus_frozen","frozen_improvement","geometry_improvement"):
            vals=[]
            for s in range(2243200,2243205):
                if label=="geometry_minus_frozen":x=saved[s,"geometry","after"][target]-saved[s,"frozen_q","after"][target]
                else:
                    arm="frozen_q" if label=="frozen_improvement" else "geometry"
                    x=saved[s,arm,"after"][target]-saved[s,arm,"before"][target]
                vals.append(x)
            a=np.array(vals);hw=t.ppf(.975,4)*np.std(a,ddof=1)/np.sqrt(5)
            stats[label+" "+target]=[a.mean(),a.mean()-hw,a.mean()+hw]
    witness={}
    if (d/"witness.csv").exists():
        for r in read(d/"witness.csv"):
            a=evaluate(unpack(d/"actor_probe/witness.pt"),int(r["seed"]));witness[r["bank"]]=a
            err=max(err,max(abs(v-float(r[k])) for k,v in a.items()))
    ph={};post_contrasts=0; objective_error=0
    if (d/"posthoc_contrasts.csv").exists():
        for r in read(d/"posthoc.csv"):
            s=int(r["seed"]);arm=r["arm"]
            val=evaluate(unpack(d/"posthoc"/f"{s}_{arm}.pt"),2243400);ph[s,arm]=val
            chk=torch.load(ABC/"experiment_c/runs"/f"cpu_k6_s{s}_native1_raw_n32768_u1/latest.pt",weights_only=True,map_location="cpu")["learner"]
            alpha=chk["log_alpha"].exp().item() if arm=="retained" else 0
            assert alpha==float(r["applied_alpha"]) and int(r["online_labels"])==0 and int(r["q_predictions"])==524288
            err=max(err,max(abs(v-float(r["after_"+k])) for k,v in val.items()))
            trace=read(d/"posthoc"/f"{s}_{arm}_trace.csv")
            for row in trace:
                objective_error=max(objective_error,abs(float(row["mean_q"])+alpha*float(row["entropy"])-float(row["mean_objective"])))
        for r in read(d/"posthoc_contrasts.csv"):
            name=r["contrast"];target=r["target"];v=[]
            for s in range(2243200,2243205):
                a=ph[s,"retained"][target];b=ph[s,"zero"][target]
                v.append({"zero_minus_retained":b-a,"deterministic_minus_zero":saved[s,"frozen_q","after"][target]-b,
                          "retained_minus_start":a-saved[s,"frozen_q","before"][target]}[name])
            v=np.array(v);m=v.mean();half=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5)
            for key,q in (("mean",m),("lo",m-half),("hi",m+half)):err=max(err,abs(q-float(r[key])))
            stats["posthoc "+name+" "+target]=[m,m-half,m+half];post_contrasts+=1
    result=dict(arm_rows=len(rows),max_hard_easy_mean_difference=err,paired_contrasts=stats,witness=witness,
                posthoc_actors=len(ph),posthoc_contrasts=post_contrasts,max_trace_objective_identity_error=objective_error)
    print(result)
    (HERE/"actor_diagnostic_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    assert err<=1/16384 and objective_error<1e-6
if __name__=="__main__":main()
