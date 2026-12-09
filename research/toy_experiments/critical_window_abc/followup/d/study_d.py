from pathlib import Path
import csv
import itertools
import json
import sys
import numpy as np
import torch
from scipy.stats import t

HERE=Path(__file__).resolve().parent
C=HERE.parents[1]/"experiment_c"
sys.path.insert(0,str(C))
from environment import SEEDS, Decoder, make_contexts, success, pilot
from learner import Learner, BATCH
from train import configure, evaluate, checkpoint, write_log, WARM, MAX_N

HORIZON=32768
CELLS=("baseline","corner","enriched","both")
REFERENCE=2243400


def location(seed,cell):
    if cell=="baseline":
        return C/"runs"/f"cpu_k6_s{seed}_native1_raw_n32768_u1"
    return HERE/"runs"/f"s{seed}_{cell}"


def contexts(seed):
    return make_contexts(seed,MAX_N)[:HORIZON]


def masks(obs):
    hard=obs[:,1].abs().numpy()>.8
    signed=(2*(obs[:,0].numpy()>0)+(obs[:,1].numpy()>0)).astype(int)
    return hard,np.where(hard,signed,-1)


def collector(seed,obs,enabled):
    hard,_=masks(obs)
    selected=np.zeros(len(obs),bool)
    rng=np.random.default_rng(np.random.SeedSequence([seed,3401]))
    if enabled:
        selected=hard&(rng.random(len(obs))<.25)
        selected[:WARM]=False
    cmds=torch.zeros_like(obs[:,:2])
    if selected.any():
        mags=torch.tensor(rng.uniform(.75,1,(int(selected.sum()),2)),dtype=torch.float32)
        cmds[selected]=obs[selected,:2].sign()*mags
    source=np.where(selected,2,1).astype(np.uint8)
    source[:WARM]=0
    return source,cmds


class ObservedReplay:
    def __init__(self,ids,seed):
        self.ids=ids
        self.counts=np.zeros((4,2),dtype=int)
        self.index=np.empty((4,2,len(ids)),dtype=np.int32)
        self.rng=np.random.default_rng(np.random.SeedSequence([seed,3402]))

    def see(self,i,reward):
        s=self.ids[i]
        if s>=0:
            y=int(reward)
            self.index[s,y,self.counts[s,y]]=i
            self.counts[s,y]+=1

    def enrich(self,ix):
        new=ix.copy()
        task=self.ids[ix]
        for s,(neg,pos) in enumerate(self.counts):
            if neg==0 or pos==0:
                continue
            slots=np.flatnonzero(task==s)
            split=len(slots)//2
            for y,indices in ((1,slots[:split]),(0,slots[split:])):
                new[indices]=self.index[s,y,self.rng.integers(self.counts[s,y],size=len(indices))]
        return new


def write_rows(path,rows):
    if rows:
        write_log(path,rows)


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def ci(values):
    x=np.asarray(values,float)
    n=len(x)
    m=x.mean()
    err=t.ppf(.975,n-1)*x.std(ddof=1)/np.sqrt(n)
    perm=np.asarray(list(itertools.product((-1,1),repeat=n)))@x/n
    return dict(n=n,mean=m,lo=m-err,hi=m+err,
                signflip_p=np.mean(abs(perm)>=abs(m)-1e-13),each=json.dumps(x.tolist()))
