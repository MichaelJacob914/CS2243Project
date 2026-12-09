"""Post-D3 offline controls. See POSTHOC.md for the separate disclosure and contrasts."""
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from study_d import BATCH,HERE,REFERENCE,SEEDS,Decoder,Learner,checkpoint,configure,location,make_contexts,write_rows,ci,read
from actor_probe import score


def entropy(actor,obs):
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(2243409)
        _,log_prob=actor(obs)
    return -log_prob.mean().item()


def run(config):
    seed,arm=config
    root=HERE/"posthoc"
    root.mkdir(exist_ok=True)
    dest=root/f"{seed}_{arm}.json"
    if dest.exists():
        return json.loads(dest.read_text())
    configure(seed)
    dec=Decoder(6,"cpu")
    model=Learner("cpu")
    saved=torch.load(location(seed,"baseline")/"latest.pt",weights_only=True)["learner"]
    model.restore(saved)
    for system in (model.qa,model.qw):
        system.requires_grad_(False)
    archived=saved["log_alpha"].exp().item()
    alpha=archived if arm=="retained" else 0.
    obs=make_contexts(2243404,32768)
    generator=torch.Generator().manual_seed(2243405)
    test=make_contexts(REFERENCE,4096,balanced=True)
    p=dec.prepare(test)
    before=score(model.actor,test,dec,p)
    before_h=entropy(model.actor,test)
    opt=torch.optim.Adam(model.actor.parameters(),lr=3e-4)
    torch.manual_seed(seed+3408)
    tick=time.perf_counter()
    block=np.zeros(3)
    rows=[]
    for i in range(2048):
        ix=torch.randint(len(obs),(BATCH,),generator=generator)
        o=obs[ix]
        w,lp=model.actor(o)
        q=model.qw(o,w).min(-1).values
        obj=(q-alpha*lp).mean()
        opt.zero_grad()
        (-obj).backward()
        opt.step()
        block+=np.array([q.detach().mean().item(),-lp.detach().mean().item(),obj.detach().item()])
        if (i+1)%256==0:
            rows.append(dict(updates=i+1,mean_q=block[0]/256,entropy=block[1]/256,
                             mean_objective=block[2]/256))
            block[:]=0
    elapsed=time.perf_counter()-tick
    after=score(model.actor,test,dec,p)
    result=dict(seed=seed,arm=arm,archived_alpha=archived,applied_alpha=alpha,
                gaussian_rng=seed+3408,updates=2048,q_predictions=BATCH*2048,
                online_labels=0,evaluation_labels=2*len(test),extra_entropy_policy_samples=2*len(test),
                before_entropy=before_h,after_entropy=entropy(model.actor,test),seconds=elapsed,
                **{"before_"+k:v for k,v in before.items()},**{"after_"+k:v for k,v in after.items()})
    checkpoint(root/f"{seed}_{arm}.pt",model.actor.state_dict())
    write_rows(root/f"{seed}_{arm}_trace.csv",rows)
    dest.write_text(json.dumps(result,indent=2))
    return result


if __name__=="__main__":
    jobs=[(s,arm) for s in SEEDS["training"] for arm in ("retained","zero")]
    with ProcessPoolExecutor(2) as pool:
        rows=list(pool.map(run,jobs))
    write_rows(HERE/"posthoc.csv",rows)
    frozen={int(r["seed"]):r for r in read(HERE/"actor_probe.csv") if r["arm"]=="frozen_q"}
    refs={(r["seed"],r["arm"]):r for r in rows}
    results=[]
    for target in ("hard","easy","J"):
        d=[]
        for s in SEEDS["training"]:
            a,b=refs[s,"retained"],refs[s,"zero"]
            assert a["before_"+target]==b["before_"+target]==float(frozen[s]["before_"+target])
            d.append([b["after_"+target]-a["after_"+target],
                      float(frozen[s]["after_"+target])-b["after_"+target],
                      a["after_"+target]-a["before_"+target]])
        for contrast,vals in zip(("zero_minus_retained","deterministic_minus_zero","retained_minus_start"),
                                 np.array(d).T):
            results.append(dict(target=target,contrast=contrast,**ci(vals)))
    write_rows(HERE/"posthoc_contrasts.csv",results)
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(11,3.4),layout="constrained")
    for ax,field,scale in zip(axes,("after_hard","after_easy","after_entropy"),(100,100,1)):
        for s in SEEDS["training"]:
            a,b=refs[s,"retained"],refs[s,"zero"]
            ax.plot([0,1],scale*np.array([a[field],b[field]]),"o-",alpha=.7,lw=1.2)
        ax.set_xticks([0,1],["Archived alpha","Alpha = 0"])
        ax.set_xlim(-.18,1.18)
        ax.set_ylabel({"after_hard":"Hard deterministic success (%)","after_easy":"Easy deterministic success (%)",
                       "after_entropy":"Conditional policy entropy (nats)"}[field])
        ax.grid(axis="y",alpha=.18)
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"posthoc_entropy.{ext}",dpi=180)
    plt.close(fig)
