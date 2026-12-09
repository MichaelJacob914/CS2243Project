"""Independent execution parity against the original full FP64 repo sampler and geometry."""
import argparse
import json
import numpy as np
import torch
from environment import Decoder, make_contexts, SEEDS, success, pilot
from train import ROOT, configure


def verify(device):
    configure(SEEDS["unit_test"])
    obs = make_contexts(SEEDS["unit_test"], 8192, device)
    zd = obs[:, -2:].cpu().double()[:, None]
    out = []
    for k in (0,2,6,11):
        dec = Decoder(k,device)
        prepared = dec.prepare(obs)
        for arm in ("native", "physical", "identity"):
            command = torch.randn(len(obs), 2, device=device)
            dec.arm, dec.bound = arm, .25 if arm=="physical" else 1.
            if arm=="identity":
                command = (prepared[:,:2]-prepared[:,2:])/dec.s
            actual = dec.decode(prepared,command)
            w = command if arm!="physical" else (prepared[:,:2]+.25*command-prepared[:,2:])/dec.s
            ref = pilot.steered_ddim_sample(dec.grid.model,{},zd,k,w.cpu().double()[:,None])[:,0].numpy()
            err = np.max(abs(ref-actual.cpu().numpy()))
            o = obs.cpu().numpy()
            route,end = pilot.predicates(pilot.trajectory(ref),o[:,0],.25*o[:,1])
            miss = int(np.sum((route & end)!=success(obs,actual).cpu().numpy()))
            assert err < 3e-6 and miss==0, (k,arm,err,miss)
            out.append(dict(device=device,k=k,arm=arm,n=len(obs),max_abs_err=float(err),mismatch=miss))
    (ROOT/f"decoder_parity_{device}.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("device",choices=["cpu","cuda"])
    verify(p.parse_args().device)
