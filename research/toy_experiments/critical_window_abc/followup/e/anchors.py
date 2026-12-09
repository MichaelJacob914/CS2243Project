"""Pretraining threshold anchors, with privileged witnesses hermetically outside RL."""
import json
import numpy as np
import torch
from ecoordinates import E,Decoder,SEEDS,make_contexts,selected,success,PrefixCoordinates,read
from calibrate import oracle_commands
from learner import Actor
from train import configure


def rate(binary):
    return dict(all=binary.mean().item(),easy=binary.reshape(2,2,2,-1)[:,0].mean().item())


def main():
    kstar=selected()
    reps=read(E/"representation.csv")
    anchor=make_contexts(SEEDS["lower_anchor"],4096,balanced=True)
    fit=make_contexts(SEEDS["witness_fit"],32768)
    test=make_contexts(SEEDS["witness_test"],4096,balanced=True)
    records=[]
    for k in (0,kstar):
        dec=Decoder(k,"cpu")
        pa,pf,pt=(dec.prepare(x) for x in (anchor,fit,test))
        commands=oracle_commands(dec,fit,pf)
        for name,transform in (("raw",lambda x:x),("prefix",PrefixCoordinates(None,None,"cpu"))):
            xa,xf,xt=map(transform,(anchor,fit,test))
            init=[]
            for seed in SEEDS["training"]:
                configure(seed)
                actor=Actor(7)
                with torch.no_grad():
                    init.append(rate(success(anchor,dec.decode(pa,actor(xa,True)))))
            configure(SEEDS["witness_fit"])
            witness=Actor(7)
            opt=torch.optim.Adam(witness.parameters(),lr=3e-4)
            for _ in range(2048):
                ix=torch.randint(len(fit),(256,))
                loss=(witness(xf[ix],True)-commands[ix]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                achieved=rate(success(test,dec.decode(pt,witness(xt,True))))
            records.append(dict(k=k,rep=name,untrained=init,base=rate(success(anchor,dec.base(pa))),
                witness=achieved,oracle={s:float(reps[k]["oracle_"+s]) for s in ("all","easy")}))
    groups={}
    for s in ("all","easy"):
        low=max(max(r["base"][s],max(x[s] for x in r["untrained"])) for r in records)
        high=min(r["oracle"][s] for r in records)
        threshold=(low+high)/2
        groups[s]=dict(lower=low,upper=high,threshold=threshold,headroom=high-low,
            valid=bool(high-low>=.04 and all(r["witness"][s]>=threshold for r in records)))
    path=E/"thresholds.json"
    result=dict(groups=groups,cells=records)
    if path.exists():
        assert json.loads(path.read_text())==result, "Anchor values differ from frozen thresholds"
    else:
        path.write_text(json.dumps(result,indent=2))
    print(groups,flush=True)


if __name__=="__main__":
    main()
