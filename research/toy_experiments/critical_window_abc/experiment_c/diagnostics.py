"""Post-hoc probes of frozen reward-only checkpoints; never supply labels to learning."""
import csv
import json
import numpy as np
import torch
from environment import Decoder, SEEDS, make_contexts, success, pilot
from train import configure, ROOT, FeatureMap
from learner import Learner


def within_prefix_error(labels, scores):
    # AUC ranking error within one prefix/task; equally weight informative
    # prefixes rather than treating random actions as independent replications.
    correct = labels[:,:,None].bool() & ~labels[:,None,:].bool()
    diff = scores[:,:,None] - scores[:,None,:]
    counts = correct.sum(dim=(1,2))
    misses = ((diff<0).float()+.5*(diff==0).float()) * correct
    return (misses.sum(dim=(1,2))[counts>0]/counts[counts>0]).mean().item()


def gradient_snr(model, obs, optimizer_state=None):
    grads, actor_entropy = [], []
    for _ in range(64):
        ix=torch.randint(len(obs),(256,))
        w, lp=model.actor(obs[ix])
        q=model.qw(obs[ix],w).min(-1).values
        reward_grad=torch.autograd.grad(-q.mean(),model.actor.parameters(),retain_graph=True)
        entropy_grad=torch.autograd.grad(lp.mean(),model.actor.parameters())
        grads.append(torch.cat([g.flatten() for g in reward_grad]).detach())
        actor_entropy.append(torch.cat([g.flatten() for g in entropy_grad]).detach())
    def stats(g):
        mean_norm=g.mean(0).norm().item()
        variance=g.var(0).sum().item()
        return mean_norm,variance,mean_norm/np.sqrt(variance) if variance>0 else None
    gr,ge=torch.stack(grads),torch.stack(actor_entropy)
    result={}
    def put(name,tensor):
        v=(None,None,None) if tensor is None else stats(tensor)
        result.update(dict(zip([name+"_mean_norm",name+"_cov_trace",name+"_snr"],v)))
    put("reward_grad",gr)
    put("unit_entropy_grad",ge)
    total=reward_marginal=entropy_marginal=entropy_component=None
    check_error=None
    if optimizer_state is not None:
        opt=optimizer_state["opt_a"]
        group=opt["param_groups"][0]
        moments=[opt["state"][i] for i in group["params"]]
        steps={int(v["step"].item()) for v in moments}
        assert len(steps)==1 and not group["amsgrad"] and group["weight_decay"]==0
        t=steps.pop()+1
        m=torch.cat([v["exp_avg"].flatten() for v in moments])
        v=torch.cat([s["exp_avg_sq"].flatten() for s in moments])
        b1,b2=group["betas"]
        def adam(g):
            m_next=b1*m+(1-b1)*g
            v_next=b2*v+(1-b2)*g.square()
            return -(group["lr"]/(1-b1**t))*m_next/(v_next.sqrt()/(1-b2**t)**.5+group["eps"])
        entropy_component=ge*optimizer_state["log_alpha"].exp()
        total=adam(gr+entropy_component)
        fixture=torch.nn.Parameter(torch.zeros_like(m))
        ref=torch.optim.Adam([fixture],lr=group["lr"],betas=(b1,b2),eps=group["eps"])
        ref.state[fixture]={"step":moments[0]["step"].clone(),"exp_avg":m.clone(),"exp_avg_sq":v.clone()}
        fixture.grad=(gr+entropy_component)[0].clone()
        ref.step()
        check_error=float((fixture.detach()-total[0]).abs().max())
        assert check_error < 1e-7,check_error
        # Marginal changes to the actual step, conditional on BOTH current
        # moment buffers. Adam is nonlinear, so the marginals are not additive.
        reward_marginal=total-adam(entropy_component)
        entropy_marginal=total-adam(gr)
    put("weighted_entropy_grad",entropy_component)
    put("actual_adam_step",total)
    put("adam_reward_marginal",reward_marginal)
    put("adam_entropy_marginal",entropy_marginal)
    result["adam_vs_torch_max_error"]=check_error
    return result


def probe_run(path,n):
    d=json.loads((path/"final.json").read_text())
    k,seed=d["k"],d["seed"]
    configure(SEEDS["diagnostics"])
    dec=Decoder(k,"cpu")
    model=Learner("cpu")
    state=torch.load(path/f"models_{n}.pt",weights_only=True)
    for name,value in state.items():
        getattr(model,name).load_state_dict(value)
    obs=make_contexts(SEEDS["diagnostics"],64,balanced=True)
    rng=np.random.default_rng(SEEDS["diagnostics"])
    num=len(obs)
    v=torch.as_tensor(rng.uniform(-1,1,size=(num*32,2)),dtype=torch.float32)
    p=dec.prepare(obs)
    obs_many=obs.repeat_interleave(32,dim=0)
    prep=p.repeat_interleave(32,dim=0)
    with torch.no_grad():
        a=dec.decode(prep,v)
        label=success(obs_many,a).reshape(num,32)
        qa=model.qa(obs_many[:,:5],a).min(-1).values.reshape(num,32)
        qw=model.qw(obs_many,v).min(-1).values.reshape(num,32)
        # Exact good-command measure conditional on the observed task and prefix.
        threshold=pilot.inverse(lambda y:dec.grid.route(y,k,20),pilot.R_MIN)
        route_fraction=((obs[:,0]*p[:,2]+dec.s-threshold)/(2*dec.s)).clamp(0,1)
        target,tol=obs[:,1]*.25,obs[:,4]*.05
        slope=.25*dec.grid.suffix_e[k]
        lo=torch.maximum(p[:,3]-dec.s,(target-tol)/slope)
        hi=torch.minimum(p[:,3]+dec.s,(target+tol)/slope)
        box_fraction=route_fraction*(hi-lo).clamp_min(0)/(2*dec.s)
    va=v.detach().requires_grad_()
    dw=torch.autograd.grad(model.qw(obs_many,va).min(-1).values.sum(),va)[0].detach()
    y=prep[:,2:]+dec.s*v
    ix=torch.floor(y[:,0]/dec.delta).long()+dec.extent*4096
    route_deriv=dec.s*(dec.table[ix+1]-dec.table[ix])/dec.delta
    side=obs_many[:,0]
    dx=.8*(1-.25)*side*route_deriv/.35
    de=torch.full_like(dx,dec.s*.25*dec.grid.suffix_e[k]/.1)
    jac=torch.zeros(len(v),3,2)
    jac[:,0,0]=dx
    jac[:,1,1]=de
    jac[:,2,1]=-de
    m=torch.stack((.8*.75*side*a[:,0]/.35-1,
                   (.25*a[:,1]-.25*obs_many[:,1]+.05)/.1,
                   (.25*obs_many[:,1]+.05-.25*a[:,1])/.1),dim=-1)
    violated=m<0
    j=m.masked_fill(~violated,-torch.inf).argmax(-1) # nearest violated boundary
    direction=jac[torch.arange(len(v)),j]
    mask=violated.any(-1) & (dw.norm(dim=-1)>1e-10) & (direction.norm(dim=-1)>1e-10)
    cosine=torch.nn.functional.cosine_similarity(dw[mask],direction[mask])
    conflict=((jac*direction[:,None,:]).sum(-1)<0) & violated
    with (path/"curve.csv").open() as f:
        row=next(r for r in csv.DictReader(f) if int(r["n"])==n)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEEDS["diagnostics"])
        train_obs=make_contexts(seed,65536)[:n]
        # The checkpoint model bundles for intermediate times do not contain
        # the scalar temperature. Report the entropy gradient per unit alpha
        # and its separate block-averaged weight, not a falsely exact product.
        opt_state=(torch.load(path/"latest.pt",weights_only=True)["learner"] if n==d["horizon"] else None)
        signal=gradient_snr(model,train_obs,opt_state)
    result=dict(seed=seed,k=k,n=n,uniform_good_fraction=box_fraction.mean().item(),
                empirical_uniform_good=label.mean().item(),
                informative_prefix_fraction=((label.sum(-1)>0)&(label.sum(-1)<32)).float().mean().item(),
                qa_rank_error=within_prefix_error(label,qa),qw_rank_error=within_prefix_error(label,qw),
                qw_gradient_alignment=cosine.mean().item(),fraction_violated=mask.float().mean().item(),
                violated_margin_conflict=conflict.any(-1)[mask].float().mean().item(),
                opposite_margin_worsened=((jac*direction[:,None,:]).sum(-1)<0).any(-1)[mask].float().mean().item(),
                positive_replay=float(row["positive_replay"]),J=float(row["J"]),
                previous_block_mean_alpha=float(row["alpha"]),**signal)
    for group,selected in (("easy",obs[:,1].abs()<.8),("hard",obs[:,1].abs()>.8)):
        l=label[selected]
        informative=(l.sum(-1)>0) & (l.sum(-1)<32)
        result.update({group+"_uniform_good":box_fraction[selected].mean().item(),
                       group+"_informative_fraction":informative.float().mean().item(),
                       group+"_qw_rank_error":within_prefix_error(l,qw[selected]) if informative.any() else None})
    with torch.no_grad():
        actor_w=model.actor(obs,True)
        actor_y=p[:,2:]+dec.s*actor_w
        ai=torch.floor(actor_y[:,0]/dec.delta).long()+dec.extent*4096
        slope_r=dec.s*(dec.table[ai+1]-dec.table[ai])/dec.delta
        at_actor=torch.zeros(len(obs),3,2)
        at_actor[:,0,0]=.8*.75*obs[:,0]*slope_r/.35
        at_actor[:,1,1]=dec.s*.25*dec.grid.suffix_e[k]/.1
        at_actor[:,2,1]=-at_actor[:,1,1]
        at_actor*=1-actor_w.square()[:,None,:]
    for name,js in (("command",jac),("pre_tanh",jac*(1-v.square())[:,None,:]),
                    ("at_actor_mean_pre_tanh",at_actor)):
        # Columns are orthogonal; their norms are its two singular values.
        cols=js.norm(dim=1)
        small,large=cols.amin(-1),cols.amax(-1)
        rank=small>1e-8
        result.update({name+"_svmin":small.median().item(),name+"_svmax":large.median().item(),
                       name+"_cond_median":(large[rank]/small[rank]).median().item(),
                       name+"_rank_loss":(~rank).float().mean().item(),
                       name+"_route_norm":js[:,0].norm(dim=-1).median().item(),
                       name+"_landing_norm":js[:,1].norm(dim=-1).median().item()})
    return result


if __name__=="__main__":
    configure(SEEDS["diagnostics"])
    context=make_contexts(SEEDS["diagnostics"],4096,balanced=True)
    differences=[]
    for seed in SEEDS["training"]:
        warm=make_contexts(seed,65536)[:1024]
        raw=FeatureMap("duplicate",warm,"cpu")(context)[:,7:]
        prefix=FeatureMap("prefix",warm,"cpu")(context)[:,7:]
        differences.append({"seed":seed,"r_rms":(raw[:,0]-prefix[:,0]).square().mean().sqrt().item(),
                            "e_rms":(raw[:,1]-prefix[:,1]).square().mean().sqrt().item(),
                            "max_abs":(raw-prefix).abs().max().item()})
    (ROOT/"feature_distance.json").write_text(json.dumps(differences,indent=2))
    records=[]
    for f in sorted((ROOT/"runs").glob("*_native1_raw_n32768_u1/final.json")):
        for n in (8192,16384,32768):
            records.append(probe_run(f.parent,n))
    if records:
        with (ROOT/"mechanism_diagnostics.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=records[0])
            w.writeheader()
            w.writerows(records)
    if len(records)==60:
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(9,6),layout="constrained")
        panels=(("positive_replay","Positive fraction in replay"),
                ("qw_rank_error","Noise critic: within-prefix rank error"),
                ("qw_gradient_alignment","Noise critic: alignment to violated margin"),
                ("reward_grad_snr","Reward-only objective-gradient SNR"))
        for ax,(measure,title) in zip(axes.flat,panels):
            for k,color in ((0,"#294e76"),(2,"#b54a22"),(6,"#308568"),(11,"#784f8e")):
                ns=[8192,16384,32768]
                y=np.array([[r[measure] for r in records if r["k"]==k and r["seed"]==seed]
                            for seed in SEEDS["training"]])
                for individual in y:
                    ax.plot(ns,individual,color=color,lw=.6,alpha=.20)
                ax.plot(ns,y.mean(0),marker="o",color=color,label=f"k={k}")
            ax.set_title(title)
            ax.set_xlabel("Training labels")
            ax.grid(alpha=.20)
        axes[0,0].legend(ncol=2)
        fig.savefig(ROOT/"critic_diagnostics.png",dpi=180)
        fig.savefig(ROOT/"critic_diagnostics.pdf")
        plt.close(fig)
