"""Re-score fixed commands and check state-conditional rank estimates without experiment code."""
from factorial_audit import ABC,FOLLOW,HERE,actor,read
from base_audit import levels,prefix,suffix
from scipy.stats import rankdata
import json
import numpy as np
import torch

def coefficients(o,w):
    aa=levels(); k=6
    je=np.sqrt(aa[:-1]*aa[1:])+np.sqrt((1-aa[:-1])*(1-aa[1:]))
    radius=np.sqrt(1-aa[k]); c=prefix(o[:,5].astype(float),k,aa)[1]
    e=o[:,6].astype(float)*np.prod(je[:k-1])*np.sqrt(aa[k]*aa[k-1])
    return np.stack((suffix(c[:,None]+radius*w[:,:,0],k,aa),
                     np.prod(je[k:])*(e[:,None]+radius*w[:,:,1])),axis=-1)

def reward(o,coeff):
    return (.6*o[:,[0]]*coeff[:,:,0]>.35)&(np.abs(.25*(coeff[:,:,1]-o[:,[1]]))<=.05)

def min_q(w,x):
    vals=[]
    for i in (0,1):
        key=f"heads.{i}."; v=x
        for a,b in ((0,1),(3,4)):
            y=v@w[f"{key}0.{a}.weight"].T+w[f"{key}0.{a}.bias"]
            v=np.tanh((y-y.mean(1,keepdims=True))/np.sqrt(y.var(1,keepdims=True)+1e-5)*w[f"{key}0.{b}.weight"]+w[f"{key}0.{b}.bias"])
        vals.append((v@w[key+"1.weight"].T+w[key+"1.bias"]).ravel())
    return np.minimum(*vals)

def grid():
    bank=np.load(FOLLOW/"critic_search.npz"); obs=bank["obs"]; axis=bank["grid"]
    reports=[]
    for seed in range(2243200,2243205):
        state=torch.load(ABC/"experiment_c/runs"/f"cpu_k6_s{seed}_native1_raw_n32768_u1/latest.pt",weights_only=True,map_location="cpu")["learner"]
        wts=lambda name:{k:v.numpy() for k,v in state[name].items()}
        out=bank[str(seed)]; chosen=[]; mismatches=0; checked=0
        for i in range(0,len(obs),64):
            o=obs[i:i+64]; expected=out[i:i+len(o)]
            w=np.concatenate([actor(wts("actor"),o)[:,None],np.broadcast_to(axis,(len(o),*axis.shape))],axis=1)
            coeff=coefficients(o,w);y=reward(o,coeff); n=len(o)
            assert np.array_equal(expected[:,0],y[:,0]) and np.array_equal(expected[:,3],y.any(1))
            qa=expected[:,4];qw=expected[:,5];ix=np.arange(n)
            assert np.array_equal(y[ix,qa],expected[:,1]) and np.array_equal(y[ix,qw],expected[:,2])
            # Verify numerical critic selectors on a block in EACH signed task, for each seed;
            # tiny FP32 ordering differences are possible, so audit chosen *outcomes* as well.
            if i%512==0:
                for tag,dim,command,old in (("qa",5,coeff,qa),("qw",7,w,qw)):
                    x=np.concatenate([np.repeat(o[:,:dim],w.shape[1],axis=0),command.reshape(-1,2).astype("f")],1)
                    q=min_q(wts(tag),x).reshape(n,-1);new=q.argmax(1)
                    mismatches+=int((old!=new).sum())
                    assert np.array_equal(y[ix,new],y[ix,old])
                    checked+=n
        hard=np.abs(obs[:,1])>.8
        reports.append(dict(seed=seed,prefixes=len(obs),hard_grid=int(out[hard,3].sum()),hard_actor=int(out[hard,0].sum()),
                            hard_QA=int(out[hard,1].sum()),hard_QW=int(out[hard,2].sum()),critic_selector_checks=checked,nonidentical_argmax_indices=mismatches))
    return reports

def probes():
    bank=np.load(FOLLOW/"d/probe_bank.npz");o=bank["o"]; u=bank["u"]; y=reward(o,coefficients(o,u))
    assert np.array_equal(y,bank["uy"])
    ci=bank["ci"]; pair=np.stack((bank["good"],bank["bad"]),axis=1)
    control=reward(o[ci],coefficients(o[ci],pair))
    assert control[:,0].all() and not control[:,1].any()
    records=read(FOLLOW/"d/probes.csv"); worst=0.; count=0;direction_worst=0.
    for r in records:
        raw=np.load(FOLLOW/"d/probe_predictions"/(r["cell"]+"_"+r["seed"]+".npz"))
        idx=(np.abs(o[:,1])>.8)==(r["target"]=="hard")
        cmd=raw["actor"].astype(float); g=raw["critic_grad"].astype(float)
        assert np.array_equal(reward(o,coefficients(o,cmd[:,None]))[:,0],raw["actual"])
        # Project the failed actor onto the rectangle of successful commands.
        near=np.column_stack((o[:,0]*np.maximum(cmd[:,0]*o[:,0],bank["r"]),
                              np.clip(cmd[:,1],bank["lo"],bank["hi"])))
        diff=near-cmd;gn=np.linalg.norm(g,axis=1);dn=np.linalg.norm(diff,axis=1)
        use=idx & bank["feas"] & ~raw["actual"] & (dn>1e-8) & (gn>1e-8)
        cos=(g[use]*diff[use]).sum(1)/(gn[use]*dn[use])
        sat=(np.abs(cmd)>.99)&(cmd*diff<0)
        for name,value in (("grad_to_good_cos",cos.mean()),("wrong_boundary_saturation",sat[use].any(1).mean()),
                           ("actor_coordinate_saturation",(abs(cmd[idx])>.99).mean())):
            direction_worst=max(direction_worst,abs(float(r[name])-value))
        for j,axis in enumerate(("route","endpoint")):
            needed=idx & bank["feas"] & ~raw["actual"] & (np.abs(diff[:,j])>1e-8)
            inc=np.sign(diff[needed,j])*g[needed,j]
            if axis+"_needs_move_n" in r:
                assert int(r[axis+"_needs_move_n"])==sum(needed)
                for key,val in (("_towards_good_grad_rate",(inc>0).mean()),("_mean_directional_derivative",inc.mean()),
                                ("_wrong_boundary_given_need",sat[needed,j].mean())):
                    direction_worst=max(direction_worst,abs(float(r[axis+key])-val))
        for tag in ("qa","qw"):
            q=raw[tag][idx]; yy=y[idx]; n=yy.sum(1); non=(n>0)&(n<yy.shape[1])
            # Mann-Whitney test statistic, ties given half credit; equal prefix weights.
            rank=rankdata(q,method="average",axis=1)
            correct=((yy*rank).sum(1)-n*(n+1)/2)[non]/(n*(yy.shape[1]-n))[non]
            c=raw["case_"+tag][idx[ci]]; delta=c[:,0]-c[:,1]
            vals={"_uniform_rank_err":1-correct.mean(),"_case_rank_err":np.mean((delta<0)+.5*(delta==0)),
                  "_uniform_brier":np.mean((q.astype(float)-yy)**2),"_case_brier":np.mean((c[:,0].astype(float)-1)**2+c[:,1].astype(float)**2)/2}
            for k,v in vals.items():
                worst=max(worst,abs(float(r[tag+k])-v));count+=1
    assert worst<2e-6 and direction_worst<2e-5
    return dict(seed_stratum_rows=len(records),verified_rank_and_brier_metrics=count,max_diff=worst,
                max_direction_saturation_error=direction_worst,natural_rewards=y.size,within_prefix_oracle_pair_rewards=2*len(ci))

if __name__=="__main__":
    ans={"grid":grid(),"probes":probes()}; print(ans)
    (HERE/"critic_audit.json").write_text(json.dumps(ans,indent=2)+"\n")
