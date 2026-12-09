"""Verify completed checkpoints and warm starts directly, without refitting learners."""
import csv
import json
import numpy as np
import torch
from environment import make_contexts, pilot
from train import ROOT, MAX_N, WARM


def audit():
    rows,shared_warm=[],{}
    for path in sorted((ROOT/"runs").glob("*/final.json")):
        cfg=json.loads(path.read_text())
        st=torch.load(path.parent/"latest.pt",map_location="cpu",weights_only=True)
        n,seed=st["n"],cfg["seed"]
        assert n==cfg["horizon"]
        assert st["learner"]["updates"]==(n-WARM)*cfg["ratio"]
        a=st["actions"].numpy()
        reward=st["rewards"].numpy()
        obs=make_contexts(seed,MAX_N)[:n].numpy()
        # Re-evaluate each label from saved executed coefficients using the
        # original segment predicate, not the learner's scalar reward.
        route,end=pilot.predicates(pilot.trajectory(a.astype(np.float64)),obs[:,0],.25*obs[:,1])
        mismatch=(route & end)!=reward.astype(bool)
        misses=int(np.count_nonzero(mismatch))
        # Equalities can round differently in the frozen FP32 learner and FP64
        # segment predicate. Distinguish near-boundary incidence from substantive
        # disagreement and retain the count rather than hiding the discrepancy.
        clearance=.8*.75*obs[:,0]*a[:,0]-.35
        slack=.05-np.abs(.25*a[:,1]-.25*obs[:,1])
        distance=np.minimum(np.abs(clearance),np.abs(slack))
        largest=float(distance[mismatch].max()) if misses else 0.
        warm=shared_warm.setdefault(seed,(a[:WARM].copy(),reward[:WARM].copy()))
        warm_diff=float(np.max(np.abs(a[:WARM]-warm[0])))
        warm_label_diff=int(np.count_nonzero(reward[:WARM]!=warm[1]))
        assert largest<2e-6 and warm_diff==0 and warm_label_diff==0,(path,misses,largest,warm_diff,warm_label_diff)
        rows.append(dict(run=path.parent.name,labels=n,binary_mismatches=misses,
                         largest_mismatch_boundary_distance=largest,
                         warm_action_max_diff=warm_diff,warm_label_mismatches=warm_label_diff,
                         updates=st["learner"]["updates"],row_count=len(st["rows"])))
    if rows:
        with (ROOT/"replay_audit.csv").open("w",newline="") as fp:
            w=csv.DictWriter(fp,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__=="__main__":
    torch.set_num_threads(1)
    audit()
