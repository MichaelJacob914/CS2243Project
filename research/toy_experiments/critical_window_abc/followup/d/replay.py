"""Reconstruct the baseline uniform replay indices (no refit) and audit every arm."""
import argparse
import numpy as np
import torch
from study_d import (BATCH,CELLS,HERE,HORIZON,SEEDS,WARM,Decoder,Learner,collector,configure,
                     contexts,location,masks,pilot,write_rows)
from probes import bounds


def baseline_visits(seed,state):
    configure(seed)
    Learner("cpu") # consume identical initialization RNG
    visits=np.zeros((3,HORIZON),np.int32)
    for i in range(WARM,HORIZON):
        torch.randn(1,2)                       # collection actor
        ix=torch.randint(i+1,(BATCH,)).numpy()
        iy=torch.randint(i+1,(BATCH,)).numpy()
        torch.randn(BATCH,2)                   # policy loss
        torch.randn(BATCH,2)                   # distillation proposal
        np.add.at(visits[0],ix,1)
        np.add.at(visits[2],iy,1)
    visits[1]=visits[0]
    assert torch.equal(torch.get_rng_state(),state["rng"])
    return visits


def audit(cells):
    out,draw,signed=[],[],[]
    uniform_reference={}
    rng_reference={}
    warm_reference={}
    dec=Decoder(6,"cpu")
    for cell in cells:
        for seed in SEEDS["training"]:
            path=location(seed,cell)/"latest.pt"
            if not path.exists():
                continue
            st=torch.load(path,weights_only=True)
            if st["n"]!=HORIZON:
                continue
            obs=contexts(seed)
            prepared=dec.prepare(obs)
            _,_,_,feas=bounds(dec,obs,prepared)
            feas=feas.numpy()
            y=st["rewards"].numpy().astype(bool)
            a=st["actions"].numpy()
            route,end=pilot.predicates(pilot.trajectory(a.astype(np.float64)),obs[:,0].numpy(),
                                       .25*obs[:,1].numpy())
            assert np.array_equal(y,route&end)
            hard,ids=masks(obs)
            source,directed=collector(seed,obs,cell in ("both","corner"))
            if cell=="baseline":
                visits=baseline_visits(seed,st)
                uniform_reference[seed]=visits[1:].copy()
                rng_reference[seed]=st["rng"]
                warm_reference[seed]=(a[:WARM].copy(),y[:WARM].copy())
            else:
                visits=st["visits"].numpy()
                assert np.array_equal(source,st["source"].numpy())
                assert np.array_equal(visits[1:],uniform_reference[seed])
                assert torch.equal(rng_reference[seed],st["rng"])
                wa,wy=warm_reference[seed]
                assert np.array_equal(wa,a[:WARM]) and np.array_equal(wy,y[:WARM])
                ix=source==2
                if ix.any():
                    expected=dec.decode(prepared[ix],directed[ix])
                    assert torch.allclose(st["actions"][ix],expected,rtol=0,atol=1e-6)
            assert np.all(visits.sum(axis=1)==31744*BATCH)
            # Unsteered warm paths need not be attainable in the replacement box.
            assert not (y[WARM:]&~feas[WARM:]).any()
            for q in range(4):
                keep=ids==q
                assert visits[0,keep].sum()==visits[1,keep].sum()
                signed.append(dict(seed=seed,cell=cell,hard_signed_task=q,rows=int(keep.sum()),
                    positives=int((keep&y).sum()),warm_positives=int((keep[:WARM]&y[:WARM]).sum()),
                    first_positive_label=int(np.flatnonzero(keep&y)[0])+1 if (keep&y).any() else None,
                    qa_draws=int(visits[0,keep].sum()),actor_draws=int(visits[1,keep].sum()),
                    distill_draws=int(visits[2,keep].sum()),qa_positive_draws=int(visits[0,keep&y].sum()),
                    actor_positive_draws=int(visits[1,keep&y].sum())))
            for name,mask in (("easy",~hard),("hard",hard)):
                for sname,smask in (("all",np.ones(len(y),bool)),("warm",source==0),
                                     ("actor",source==1),("directed",source==2)):
                    take=mask & smask
                    iy=np.flatnonzero(take&y)
                    out.append(dict(seed=seed,cell=cell,target=name,source=sname,
                                    collected=int(take.sum()),positive=len(iy),
                                    feasible_collected=int((take&feas).sum()),
                                    positives_inside_feasible=int((take&y&feas).sum()),
                                    rate=len(iy)/take.sum() if take.any() else None,
                                    first_positive_label=int(iy[0]+1) if len(iy) else None))
                for tag,v in zip(("qa","actor","distill"),visits):
                    for group,smask in (("all",np.ones(len(y),bool)),("warm",source==0),
                                        ("actor",source==1),("directed",source==2)):
                        take=mask & smask
                        draw.append(dict(seed=seed,cell=cell,target=name,source=group,consumer=tag,
                                         draws=int(v[take].sum()),positive_draws=int(v[take&y].sum()),
                                         unique_positive_rows=int(((v>0)&take&y).sum()),
                                         unique_rows=int(((v>0)&take).sum())))
    return out,draw,signed


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",action="store_true")
    args=p.parse_args()
    rows,draw,signed=audit(("baseline",) if args.baseline else CELLS)
    write_rows(HERE/"collection.csv",rows)
    write_rows(HERE/"replay_draws.csv",draw)
    write_rows(HERE/"signed_replay.csv",signed)
