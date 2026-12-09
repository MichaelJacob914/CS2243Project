"""Replay the final actors for all four cells via independent original suffix executions."""
import itertools
import json
import numpy as np
import torch
from ecoordinates import E,C,make_contexts,SEEDS,Decoder,selected,write
from learner import Actor
from pilot import steered_ddim_sample


def main():
    kstar=selected()
    torch.set_num_threads(1)
    obs=make_contexts(SEEDS["final"],4096,balanced=True)
    z=obs[:,-2:].double().numpy()
    rows=[]
    for k,rep,seed in itertools.product((0,kstar),("raw","prefix"),SEEDS["training"]):
        dest=(C if rep=="raw" else E)/"runs"/f"cpu_k{k}_s{seed}_native1_raw_n32768_u1"
        if not (dest/"final.json").exists():
            continue
        dec=Decoder(k,"cpu")
        actor=Actor(7)
        actor.load_state_dict(torch.load(dest/"models_32768.pt",weights_only=True)["actor"])
        features=obs.clone()
        if rep=="prefix":
            features[:,-2]=torch.from_numpy(dec.grid.route(z[:,0],0,kstar)).float()
            features[:,-1]=torch.from_numpy(dec.grid.prefix_e[kstar]*z[:,1]).float()
        with torch.no_grad():
            cmd=actor(features,True)
            coeff=steered_ddim_sample(dec.grid.model,{},torch.from_numpy(z[:,None,:]),k,cmd.double()[:,None,:])[:,0]
            safe=.6*obs[:,0]*coeff[:,0]>.35
            precise=(.25*coeff[:,1]-.25*obs[:,1]).abs()<=.05
            binary=(safe&precise).reshape(8,-1)
            original=json.loads((dest/"final.json").read_text())["untouched"]["by_task"]
            delta=(binary.float().mean(1)-torch.tensor(original))*4096
            fast=dec.decode(dec.prepare(obs),cmd)
            err=(fast.double()-coeff).abs().max().item()
            # Only a sub-ulp boundary can change the original FP32 label; never hide it.
            assert torch.max(torch.abs(delta))<=1 and err<2e-5
            rows.append(dict(k=k,rep=rep,seed=seed,n=len(obs),max_abs_coefficient_error=err,
                             signed_cell_count_differences=";".join(str(int(x)) for x in delta.tolist())))
    write(E/"verification.csv",rows)
    print("verified final actors",len(rows),flush=True)


if __name__=="__main__":
    main()
