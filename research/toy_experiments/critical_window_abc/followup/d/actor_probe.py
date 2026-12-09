"""Offline fixed-critic vs privileged actor-only optimization. No primary fit reads this."""
import time
import json
import os
from concurrent.futures import ProcessPoolExecutor
import torch
from study_d import (BATCH,HERE,REFERENCE,SEEDS,Decoder,Learner,checkpoint,configure,
                     location,make_contexts,success,write_rows)
from learner import Actor
from calibrate import oracle_commands


def score(actor,obs,decoder,prepared):
    with torch.no_grad():
        w=actor(obs,True)
        out=decoder.decode(prepared,w)
        y=success(obs,out).reshape(2,2,2,-1)
        return dict(J=y.mean().item(),easy=y[:,0].mean().item(),hard=y[:,1].mean().item(),
                    saturation=(w.abs()>.99).float().mean().item())


def optimize(config):
    seed,arm=config
    configure(seed)
    root=HERE/"actor_probe"
    root.mkdir(exist_ok=True)
    dest=root/f"{seed}_{arm}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    dec=Decoder(6,"cpu")
    model=Learner("cpu")
    model.restore(torch.load(location(seed,"baseline")/"latest.pt",weights_only=True)["learner"])
    model.qa.requires_grad_(False)
    model.qw.requires_grad_(False)
    obs=make_contexts(2243404,32768)
    p=dec.prepare(obs)
    g=torch.Generator().manual_seed(2243405)
    val=make_contexts(REFERENCE,4096,balanced=True)
    pv=dec.prepare(val)
    before=score(model.actor,val,dec,pv)
    opt=torch.optim.Adam(model.actor.parameters(),lr=3e-4)
    tick=time.perf_counter()
    trace=[]
    block=0.
    for j in range(2048):
        ix=torch.randint(len(obs),(BATCH,),generator=g)
        o=obs[ix]
        w=model.actor(o,True)
        if arm=="frozen_q":
            objective=model.qw(o,w).min(-1).values.mean()
        else:
            a=dec.decode(p[ix],w)
            r=(.8*.75*o[:,0]*a[:,0]-.35)/.35
            lo=(.25*a[:,1]-.25*o[:,1]+.05)/.10
            hi=(.25*o[:,1]+.05-.25*a[:,1])/.10
            objective=(torch.sigmoid(r/.1)*torch.sigmoid(lo/.1)*torch.sigmoid(hi/.1)).mean()
        opt.zero_grad()
        (-objective).backward()
        opt.step()
        block+=objective.detach().item()
        if (j+1)%256==0:
            trace.append(dict(updates=j+1,objective=block/256))
            block=0.
    seconds=time.perf_counter()-tick
    after=score(model.actor,val,dec,pv)
    checkpoint(root/f"{seed}_{arm}.pt",model.actor.state_dict())
    write_rows(root/f"{seed}_{arm}_trace.csv",trace)
    result=dict(seed=seed,arm=arm,updates=2048,state_draws=2048*256,
                frozen_q_predictions=2048*256 if arm=="frozen_q" else 0,
                privileged_smooth_score_calls=2048*256 if arm=="geometry" else 0,
                evaluation_hard_reward_calls=2*len(val),seconds=seconds,
                **{"before_"+k:v for k,v in before.items()},**{"after_"+k:v for k,v in after.items()})
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result,indent=2))
    os.replace(tmp,dest)
    return result


def witness():
    if (HERE/"witness.csv").exists() and (HERE/"actor_probe"/"witness.pt").exists():
        return
    started=time.perf_counter()
    configure(SEEDS["witness_fit"])
    dec=Decoder(6,"cpu")
    fit=make_contexts(SEEDS["witness_fit"],32768)
    y=oracle_commands(dec,fit,dec.prepare(fit))
    configure(SEEDS["witness_fit"])
    actor=Actor(7)
    opt=torch.optim.Adam(actor.parameters(),lr=3e-4)
    for _ in range(2048):
        ix=torch.randint(len(fit),(256,))
        loss=(actor(fit[ix],True)-y[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    rows=[]
    for name,s in (("archived",SEEDS["witness_test"]),("followup",REFERENCE)):
        val=make_contexts(s,4096,balanced=True)
        metrics=score(actor,val,dec,dec.prepare(val))
        if name=="archived":
            assert metrics["J"]==0.567657470703125
        rows.append(dict(bank=name,seed=s,oracle_command_labels=len(fit),supervised_updates=2048,
                         hard_reward_evaluations=len(val),**metrics))
    checkpoint(HERE/"actor_probe"/"witness.pt",actor.state_dict())
    write_rows(HERE/"witness.csv",rows)
    (HERE/"witness_timing.json").write_text(json.dumps(
        dict(method="perf_counter including setup, fit, scoring and I/O",seconds=time.perf_counter()-started),indent=2))


if __name__=="__main__":
    configs=[(s,arm) for s in SEEDS["training"] for arm in ("frozen_q","geometry")]
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(optimize,configs))
    write_rows(HERE/"actor_probe.csv",rows)
    witness()
