"""Can the *archived* critics select good commands when search replaces the actor?

Offline diagnostic, not an equal-compute policy. Labels are used to evaluate
fixed choices and the hindsight best-of-grid only, never to select by QA/QW.
"""
import csv
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"d"))
from study_d import SEEDS, Decoder, Learner, location, make_contexts, success


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    obs=make_contexts(2243711,512,balanced=True)
    dec=Decoder(6,"cpu")
    pre=dec.prepare(obs)
    axis=torch.linspace(-.99999,.99999,17)
    mesh=torch.cartesian_prod(axis,axis)
    counts=[]
    raw={}
    for seed in SEEDS["training"]:
        model=Learner("cpu")
        state=torch.load(location(seed,"baseline")/"latest.pt",weights_only=True)
        model.restore(state["learner"])
        outcomes=[]
        for o,prefix in zip(obs.split(32),pre.split(32)):
            actor_w=model.actor(o,True)
            # Candidate zero is the actor, included so that search can keep it.
            w=torch.cat((actor_w[:,None],mesh.expand(len(o),-1,-1)),dim=1)
            num=w.shape[1]
            inputs=o.repeat_interleave(num,0)
            commands=w.flatten(0,1)
            action=dec.decode(prefix.repeat_interleave(num,0),commands)
            qa=model.qa(inputs[:,:5],action).amin(1).view(len(o),num)
            qw=model.qw(inputs,commands).amin(1).view(len(o),num)
            best_a=qa.argmax(1)
            best_w=qw.argmax(1)
            reward=success(inputs,action).bool().view(len(o),num)
            idx=torch.arange(len(o))
            outcomes.append(torch.stack((reward[:,0],reward[idx,best_a],reward[idx,best_w],
                                         reward.any(1),best_a,best_w),1).numpy())
        out=np.concatenate(outcomes)
        raw[str(seed)]=out.astype(np.int16)
        for difficulty,mask in [("easy",obs[:,1].abs().numpy()<.8),("hard",obs[:,1].abs().numpy()>.8)]:
            a=out[mask]
            counts.append(dict(seed=seed,target=difficulty,prefixes=len(a),candidates=1+len(mesh),
                               single_actor=a[:,0].mean(),choose_by_QA=a[:,1].mean(),
                               choose_by_QW=a[:,2].mean(),oracle_on_candidates=a[:,3].mean(),
                               qw_recovery_given_any=a[:,2].sum()/a[:,3].sum(),
                               picker_agreement=np.mean(a[:,4]==a[:,5])))
    np.savez_compressed(HERE/"critic_search.npz",obs=obs.numpy(),grid=mesh.numpy(),**raw)
    with (HERE/"critic_search.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=counts[0])
        writer.writeheader()
        writer.writerows(counts)


if __name__=="__main__":
    main()

