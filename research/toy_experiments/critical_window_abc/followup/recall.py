"""Does the final actor succeed on contexts where an online command actually succeeded?"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"d"))
from study_d import CELLS,HORIZON,REFERENCE,SEEDS,WARM,Decoder,contexts,location,make_contexts,pilot
from learner import Actor


@torch.no_grad()
def assess(baseline_only):
    torch.set_num_threads(1)
    decoder=Decoder(6,"cpu")
    grid=decoder.grid
    t=pilot.inverse(lambda x:grid.route(x,6,20),pilot.R_MIN)
    rows=[]
    for seed in SEEDS["training"]:
        for cell in (["baseline"] if baseline_only else CELLS):
            state=torch.load(location(seed,cell)/"latest.pt",map_location="cpu",weights_only=True)
            assert state["n"]==HORIZON
            actor=Actor(7)
            actor.load_state_dict(state["learner"]["actor"])
            for split,obs in [("online",contexts(seed)[WARM:]),("novel",make_contexts(REFERENCE,4096,balanced=True))]:
                ix=np.flatnonzero(obs[:,1].abs().numpy()>.8)
                obs=obs[ix]

                side=obs[:,0].numpy()
                goal=np.sign(obs[:,1].numpy())*.30
                # Exact native box and FP64 suffix, with model's FP32 command.
                r,e=obs[:,-2:].double().numpy().T
                cr=grid.center(r,6,True)
                ce=np.sqrt(grid.a[6]*grid.a[5])*grid.prefix_e[5]*e
                s,J=decoder.s,grid.suffix_e[6]
                feasible=(side*cr+s>t)&(ce+s>=(goal-.05)/(.25*J))&(ce-s<=(goal+.05)/(.25*J))
                commands=actor(obs,deterministic=True).double().numpy()
                route=side*grid.route(cr+s*commands[:,0],6,20)>pilot.R_MIN
                landing=abs(.25*J*(ce+s*commands[:,1])-goal)<=.05
                hit=route&landing
                assert not np.any(hit&~feasible)
                strata={"feasible":feasible}
                if split=="online":
                    positive=state["rewards"][WARM:].numpy()[ix]>0
                    assert not np.any(positive&~feasible)
                    strata.update(previously_successful=positive,feasible_previous_failure=feasible&~positive)
                    if cell in ("corner","both"):
                        directed=state["source"][WARM:].numpy()[ix]==2
                        strata.update(previous_actor_success=positive&~directed,previous_directed_success=positive&directed)
                for group,mask in strata.items():
                    rows.append(dict(seed=seed,cell=cell,split=split,group=group,n=int(mask.sum()),
                                     hits=int(hit[mask].sum()),final_success=hit[mask].mean() if mask.any() else None,
                                     final_route=route[mask].mean() if mask.any() else None,
                                     final_endpoint=landing[mask].mean() if mask.any() else None))
    name="recall_baseline.csv" if baseline_only else "recall.csv"
    with (HERE/name).open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--baseline-only",action="store_true")
    assess(parser.parse_args().baseline_only)


