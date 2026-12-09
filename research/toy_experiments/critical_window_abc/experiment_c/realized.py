"""Fresh deterministic evaluation of saved final actors; no optimizer or fit labels."""
import csv
import json
import numpy as np
import torch
from environment import SEEDS, Decoder, make_contexts
from learner import Actor
from train import ROOT, FeatureMap, configure


def record():
    configure(SEEDS["diagnostics"])
    obs=make_contexts(SEEDS["final"],4096,balanced=True)
    side,goal=obs[:,0],.25*obs[:,1]
    stats,strata=[],[]
    for src in sorted((ROOT/"runs").glob("*/final.json")):
        cfg=json.loads(src.read_text())
        k,mode=cfg["k"],cfg["mode"]
        dec=Decoder(k,"cpu",cfg["arm"],cfg["bound"])
        pre=dec.prepare(obs)
        transform=FeatureMap(mode,make_contexts(cfg["seed"],65536)[:1024],"cpu")
        dim={"raw":7,"omit":5,"prefix":9,"duplicate":9}[mode]
        actor=Actor(dim)
        state=torch.load(src.parent/f"models_{cfg['horizon']}.pt",weights_only=True)
        actor.load_state_dict(state["actor"])
        with torch.no_grad():
            w=actor(transform(obs),True)
            a=dec.decode(pre,w)
            base=dec.base(pre)
        u,c=pre[:,:2],pre[:,2:]
        eps=(u-c)/dec.s
        y=u+cfg["bound"]*w if cfg["arm"]=="physical" else c+dec.s*cfg["bound"]*w
        ab=(y-c)/dec.s
        def linf(x):
            return x.abs().amax(-1).mean().item()
        clear=.8*.75*side*a[:,0]-.35
        err=(.25*a[:,1]-goal).abs()
        ok=(clear>0)&(err<=.05)
        assert ok.float().mean().item()==cfg["untouched"]["J"]
        common={name:cfg[name] for name in ("arm","bound","mode","horizon","ratio","seed","k")}
        stats.append(dict(**common,actor_linf=linf(w),absolute_linf=linf(ab),w_minus_noop_linf=linf(ab-eps),
                          input_shift_linf=linf(y-u),absolute_outside=(ab.abs().amax(-1)>1+1e-6).float().mean().item(),
                          endpoint_error=err.mean().item(),mean_signed_clearance=clear.mean().item(),
                          route_success=(clear>0).float().mean().item(),endpoint_success=(err<=.05).float().mean().item(),
                          joint=ok.float().mean().item(),actor_saturation=cfg["untouched"]["saturation"],
                          vertex_rms=cfg["untouched"]["rms_vertex"],route_coeff_rms=cfg["untouched"]["rms_route"],
                          landing_rms=cfg["untouched"]["rms_endpoint"]))
        good_sign=(side*base[:,0])>0
        precise=(.25*base[:,1]-goal).abs()<=.05
        for sign in (False,True):
            for end in (False,True):
                select=(good_sign==sign)&(precise==end)
                strata.append(dict(**common,base_sign_correct=sign,base_endpoint_precise=end,n=int(select.sum()),
                                   learned_joint=ok[select].float().mean().item(),
                                   learned_endpoint=(err[select]<=.05).float().mean().item(),
                                   learned_safe_route=(clear[select]>0).float().mean().item(),
                                   mean_abs_landing_move=(.25*(a[select,1]-base[select,1])).abs().mean().item()))
    for filename,rows in (("realized_commands.csv",stats),("learned_strata.csv",strata)):
        if not rows:
            continue
        with (ROOT/filename).open("w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    record()
