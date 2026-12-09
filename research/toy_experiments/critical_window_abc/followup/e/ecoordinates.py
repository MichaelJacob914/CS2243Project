"""Shared immutable-source access and the equal-width prefix coordinate transform."""
import csv
import json
from pathlib import Path
import sys
import torch

E=Path(__file__).resolve().parent
STUDY=E.parents[1]
C=STUDY/"experiment_c"
sys.path.insert(0,str(C))
from environment import Decoder, SEEDS, make_contexts, success


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write(path,rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def selected():
    return json.loads((E/"selection.json").read_text())["selected_k"]


class PrefixCoordinates:
    def __init__(self,mode,warm_obs,device):
        self.k=selected()
        self.grid=Decoder(self.k,device).grid

    def __call__(self,obs):
        # Match Decoder.prepare's double CPU finite prefix, then the original FP32 interface.
        z=obs[:,-2:].detach().cpu().double().numpy()
        r=self.grid.center(z[:,0],self.k,False)
        e=self.grid.prefix_e[self.k]*z[:,1]
        import numpy as np
        lat=torch.as_tensor(np.column_stack((r,e)),dtype=obs.dtype,device=obs.device)
        return torch.cat((obs[:,:5],lat),dim=1)
