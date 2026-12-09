"""E checkpoint: independent final policy execution and paired curve statistics."""
from factorial_audit import ABC,FOLLOW,HERE,actor,obs_for,read,suffix_cut,weights
from base_audit import levels,prefix
from scipy.stats import t
import ast,csv,itertools,json
import numpy as np

def main():
    er=FOLLOW/"e"; gates=json.loads((er/"thresholds.json").read_text())["groups"]
    diag=read(er/"representation.csv")
    bank=np.random.default_rng(2243221).standard_normal((32768,2)).astype("f")
    obs,side,goal=obs_for(bank,(.1,.3),.25,.35,.05)
    aa=levels();je=np.sqrt(aa[:-1]*aa[1:])+np.sqrt((1-aa[:-1])*(1-aa[1:]))
    transformed=obs.copy()
    transformed[:,5]=prefix(bank[:,0].astype(float),6,aa)[0]
    transformed[:,6]=bank[:,1].astype(float)*np.prod(je[:6])
    out=[]; max_cell_error=0; signed_cells=0
    for k,rep,seed in itertools.product((0,6),("raw","prefix"),range(2243200,2243205)):
        src=(ABC/"experiment_c" if rep=="raw" else er)/"runs"/f"cpu_k{k}_s{seed}_native1_raw_n32768_u1"
        if not (src/"final.json").exists():continue
        log=read(src/"curve.csv"); config=json.loads((src/"final.json").read_text())
        w=weights(src/"models_32768.pt")
        cmd=actor(w,obs if rep=="raw" else transformed)
        r0=prefix(bank[:,0].astype(float),k,aa)[1];rad=np.sqrt(1-aa[k]) if k else 1.
        e0=np.sqrt(aa[k]*aa[k-1])*np.prod(je[:k-1])*bank[:,1].astype(float) if k else np.zeros(len(bank))
        good=(side*(r0+rad*cmd[:,0])>suffix_cut(aa,k,.25,.35))&(np.abs(.25*np.prod(je[k:])*(e0+rad*cmd[:,1])-goal)<=.05)
        J=good.reshape(8,-1).mean(1); max_cell_error=max(max_cell_error,np.abs(J-config["untouched"]["by_task"]).max());signed_cells+=8
        n=np.array([int(r["n"]) for r in log])
        Y=np.array([ast.literal_eval(r["by_task"]) for r in log])
        assert np.array_equal(n,np.arange(0,32769,1024))
        for sub,cols in (("all",np.arange(8)),("easy",np.array([0,1,4,5]))):
            curve=Y[:,cols].mean(1); scope=J[cols].mean(); u=float(diag[k]["oracle_"+sub]);thr=gates[sub]["threshold"]
            over=curve>thr;adj=np.flatnonzero(over[:-1]&over[1:]); ix=int(adj[0]) if len(adj) else len(n)-1
            count=int(n[ix]);updates=max(0,count-1024)
            pre=(k+(6 if rep=="prefix" else 0))*32768
            row=dict(k=k,rep=rep,seed=seed,stratum=sub,J_final=scope,shortfall=u-scope,normalized_shortfall=1-scope/u,
                     normalized_auc_early=((curve[1:17]+curve[:16])/2).mean(),normalized_auc_full=((curve[1:]+curve[:-1])/2).mean(),
                     restricted_labels=count,reached=int(bool(len(adj))),restricted_updates=updates,
                     restricted_charged_training_levels=pre+20*min(1024,count)+257*(20-k)*updates)
            out.append(row)
    with (HERE/"e_audit_cells.csv").open("w",newline="") as f:
        wri=csv.DictWriter(f,fieldnames=out[0]);wri.writeheader();wri.writerows(out)
    means={};compared=0;max_error=0
    if len(out)==40 and (er/"contrasts.csv").exists():
        for r in read(er/"contrasts.csv"):
            m=r["metric"]; sub=r["stratum"]; c=r["contrast"]
            if m not in out[0]:continue
            lookup={(x["seed"],x["k"],x["rep"]):x[m] for x in out if x["stratum"]==sub}
            simple=[]
            for seed in range(2243200,2243205):
                a,b,c0,d=[lookup[seed,k,rep] for k,rep in ((0,"raw"),(0,"prefix"),(6,"raw"),(6,"prefix"))]
                simple.append({"prefix_minus_raw_at_0":b-a,"prefix_minus_raw_at_intermediate":d-c0,
                               "intermediate_minus_initial_raw":c0-a,"intermediate_minus_initial_prefix":d-b,
                               "representation_by_actuation_interaction":d-c0-b+a}[c])
            v=np.asarray(simple);half=t.ppf(.975,4)*v.std(ddof=1)/np.sqrt(5); center=v.mean()
            err=max(abs(float(r[name])-q) for name,q in (("mean",center),("lower",center-half),("upper",center+half)))
            max_error=max(max_error,err);compared+=1
            if m in ("J_final","normalized_auc_early","restricted_labels"):means[f"{sub} {c} {m}"]=dict(mean=center,halfwidth=half)
    result=dict(fits=len(out)//2,signed_cells=signed_cells,actor_paths=signed_cells*4096,max_signed_success_error=max_cell_error,
                paired_contrasts=compared,max_paired_error=max_error,selected_contrasts=means)
    (HERE/"e_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:v for k,v in result.items() if k!="selected_contrasts"})
    assert max_cell_error<=1/4096 and max_error<1e-4

if __name__=="__main__":main()
