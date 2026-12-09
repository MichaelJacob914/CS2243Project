"""D1/D3 offline geometry only: paired within-prefix comparison distinct from prevalence."""
import argparse
import json
import numpy as np
import torch
from study_d import (CELLS,HERE,SEEDS,Decoder,Learner,configure,location,make_contexts,
                     pilot,success,write_rows)


def bounds(dec,obs,p):
    g=dec.grid
    t=pilot.inverse(lambda y:g.route(y,6,20),pilot.R_MIN)
    side=obs[:,0]
    lo_r=((t-side*p[:,2])/dec.s).clamp_min(-1.)
    lo_e=(((.25*obs[:,1]-.05)/(.25*g.suffix_e[6])-p[:,3])/dec.s).clamp_min(-1.)
    hi_e=(((.25*obs[:,1]+.05)/(.25*g.suffix_e[6])-p[:,3])/dec.s).clamp_max(1.)
    return lo_r,lo_e,hi_e,(lo_r<1)&(lo_e<=hi_e)


def fixed_bank():
    dec=Decoder(6,"cpu")
    obs=make_contexts(2243403,1024,balanced=True)
    p=dec.prepare(obs)
    lo_r,lo_e,hi_e,feasible=bounds(dec,obs,p)
    rng=np.random.default_rng(2243403)
    u=torch.tensor(rng.uniform(-1,1,(len(obs),32,2)),dtype=torch.float32)
    o=obs.repeat_interleave(32,dim=0)
    prep=p.repeat_interleave(32,dim=0)
    a=dec.decode(prep,u.reshape(-1,2))
    y=success(o,a).reshape(len(obs),32).bool()
    # Product of lengths in signed route-command and endpoint-command units.
    volume=(1-lo_r).clamp_min(0)*(hi_e-lo_e).clamp_min(0)/4
    eligible=feasible & (~y).any(-1)
    ci=torch.where(eligible)[0]
    q=torch.tensor(rng.uniform(0,1,(len(ci),2)),dtype=torch.float32)
    good=torch.stack((obs[ci,0]*(lo_r[ci]+(1-lo_r[ci])*q[:,0]),
                      lo_e[ci]+(hi_e[ci]-lo_e[ci])*q[:,1]),-1)
    bad=u[ci,(~y[ci]).int().argmax(-1)]
    ga,ba=dec.decode(p[ci],good),dec.decode(p[ci],bad)
    assert success(obs[ci],ga).all() and not success(obs[ci],ba).any()
    return dict(dec=dec,o=obs,p=p,u=u,uo=o,ua=a,uy=y,r=lo_r,lo=lo_e,hi=hi_e,feas=feasible,
                volume=volume,ci=ci,good=good,bad=bad,ga=ga,ba=ba)


def rank_error(y,q):
    # Pairwise ranking, positive-vs-negative within a fixed context only.
    correct=y[:,:,None]&~y[:,None,:]
    counts=correct.sum(dim=(1,2))
    mask=counts>0
    if not mask.any():
        return None
    diff=q[:,:,None]-q[:,None,:]
    bad=((diff<0).float()+.5*(diff==0).float())*correct
    return (bad.sum(dim=(1,2))[mask]/counts[mask]).mean().item()


def check(seed,cell,b):
    st=torch.load(location(seed,cell)/"latest.pt",weights_only=True)
    model=Learner("cpu")
    model.restore(st["learner"])
    o,p,y,u,ci=b["o"],b["p"],b["uy"],b["u"],b["ci"]
    with torch.no_grad():
        qa=model.qa(b["uo"][:,:5],b["ua"]).min(-1).values.reshape_as(y)
        qw=model.qw(b["uo"],u.reshape(-1,2)).min(-1).values.reshape_as(y)
        case_obs=o[ci]
        cqa=torch.stack([model.qa(case_obs[:,:5],a).min(-1).values for a in (b["ga"],b["ba"])],-1)
        cqw=torch.stack([model.qw(case_obs,a).min(-1).values for a in (b["good"],b["bad"])],-1)
        actor_cmd=model.actor(o,True)
        executed=b["dec"].decode(p,actor_cmd)
        actual=success(o,executed).bool()
        actor_qa=model.qa(o[:,:5],executed).min(-1).values
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2243406)
            sampled=model.actor(b["uo"])[0]
        sampled_a=b["dec"].decode(p.repeat_interleave(32,dim=0),sampled)
        stochastic=success(b["uo"],sampled_a).reshape_as(y)
    w=actor_cmd.clone().requires_grad_()
    actor_q=model.qw(o,w).min(-1).values
    grad=torch.autograd.grad(actor_q.sum(),w)[0]
    closest=torch.stack((o[:,0]*torch.maximum(o[:,0]*actor_cmd[:,0],b["r"]),
                         torch.minimum(torch.maximum(actor_cmd[:,1],b["lo"]),b["hi"])),dim=-1)
    d=closest-actor_cmd
    dnorm=d.norm(dim=-1)
    failed=b["feas"] & ~actual
    hard=o[:,1].abs()>.8
    rows=[]
    for name,mask in (("easy",~hard),("hard",hard)):
        m=failed & mask & (dnorm>1e-8) & (grad.norm(dim=-1)>1e-8)
        cos=torch.nn.functional.cosine_similarity(grad[m],d[m])
        logit_d=closest[m].clamp(-.999999,.999999).atanh()-actor_cmd[m].clamp(-.999999,.999999).atanh()
        gl=grad[m]*(1-actor_cmd[m].square())
        valid=(logit_d.norm(dim=-1)>1e-8)&(gl.norm(dim=-1)>1e-8)
        ccos=torch.nn.functional.cosine_similarity(gl[valid],logit_d[valid])
        def mean(x):
            return x.float().mean().item() if x.numel() else None
        row=dict(seed=seed,cell=cell,target=name,n=int(mask.sum()),feasible=mean(b["feas"][mask]),
                 exact_good_volume=mean(b["volume"][mask]),uniform_success=mean(y[mask]),
                 uniform_informative=mean(y[mask].any(-1)&(~y[mask]).any(-1)),
                 actor_J=mean(actual[mask]),actor_feasible_rate=mean(actual[mask&b["feas"]]),
                 stochastic_actor_J=mean(stochastic[mask]),
                 qa_actor_mean=mean(actor_qa[mask]),qw_actor_mean=mean(actor_q.detach()[mask]),
                 qw_missed_feasible_actor_mean=mean(actor_q.detach()[failed&mask]),
                 actor_shortfall=mean(b["feas"][mask].float()-actual[mask].float()),
                 failed_feasible=int((failed&mask).sum()),direction_n=int(m.sum()),
                 grad_to_good_cos=mean(cos),grad_positive_cos=mean(cos>0),
                 grad_norm=mean(grad[m].norm(dim=-1)),pre_tanh_to_good_cos=mean(ccos),
                 actor_coordinate_saturation=mean(actor_cmd[mask].abs()>.99),
                 wrong_boundary_saturation=mean((((actor_cmd[m].abs()>.99)&(actor_cmd[m]*d[m]<0)).any(-1))),
                 mean_distance_to_good=mean(dnorm[failed&mask]),
                 case_prefix_n=int(mask[ci].sum()))
        for j,coord in enumerate(("route","endpoint")):
            need=failed&mask&(d[:,j].abs()>1e-8)
            gj=grad[need,j]
            inc=d[need,j].sign()*gj
            row.update({coord+"_needs_move_n":int(need.sum()),
                        coord+"_towards_good_grad_rate":mean(inc>0),
                        coord+"_mean_directional_derivative":mean(inc),
                        coord+"_mean_abs_gradient":mean(gj.abs()),
                        coord+"_mean_abs_needed_move":mean(d[need,j].abs()),
                        coord+"_saturation":mean(actor_cmd[mask,j].abs()>.99),
                        coord+"_wrong_boundary_given_need":mean((actor_cmd[need,j].abs()>.99)&
                                                         (actor_cmd[need,j]*d[need,j]<0))})
        for label,values,cq in (("qa",qa,cqa),("qw",qw,cqw)):
            yy=y[mask]
            scores=values[mask]
            case=cq[mask[ci]]
            diff=case[:,0]-case[:,1]
            row.update({label+"_uniform_brier":mean((scores-yy.float()).square()),
                        label+"_uniform_rank_err":rank_error(yy,scores),
                        label+"_uniform_pos_score":mean(scores[yy]),label+"_uniform_neg_score":mean(scores[~yy]),
                        label+"_uniform_falsepos_at_half":mean(scores[~yy]>.5),
                        label+"_case_rank_err":mean((diff<0).float()+.5*(diff==0).float()),
                        label+"_case_brier":.5*mean((case[:,0]-1).square()+case[:,1].square()),
                        label+"_case_pos_score":mean(case[:,0]),label+"_case_neg_score":mean(case[:,1]),
                        label+"_uniform_min":scores.min().item(),label+"_uniform_max":scores.max().item()})
        rows.append(row)
    raw=HERE/"probe_predictions"
    raw.mkdir(exist_ok=True)
    np.savez_compressed(raw/f"{cell}_{seed}.npz",qa=qa.numpy(),qw=qw.numpy(),case_qa=cqa.numpy(),
                        case_qw=cqw.numpy(),actor=actor_cmd.numpy(),critic_grad=grad.numpy(),actual=actual.numpy())
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline",action="store_true")
    args=parser.parse_args()
    configure(2243403)
    bank=fixed_bank()
    np.savez_compressed(HERE/"probe_bank.npz",**{k:bank[k].numpy() for k in
                        ("o","u","uy","r","lo","hi","feas","volume","ci","good","bad")})
    rows=[]
    for cell in ("baseline",) if args.baseline else CELLS:
        for s in SEEDS["training"]:
            if (location(s,cell)/"final.json").exists():
                rows.extend(check(s,cell,bank))
    write_rows(HERE/"probes.csv",rows)
    (HERE/"probe_accounting.json").write_text(json.dumps(dict(
        contexts=len(bank["o"]),uniform_geometry_labels=bank["uy"].numel(),
        privileged_pair_geometry_labels=2*len(bank["ci"]),models=len(rows)//2,
        deterministic_actor_geometry_calls=(len(rows)//2)*len(bank["o"]),
        stochastic_actor_geometry_calls=(len(rows)//2)*bank["uy"].numel(),
        stochastic_action_seed=2243406),indent=2))
