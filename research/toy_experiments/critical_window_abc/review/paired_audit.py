"""Reconstruct reported path-paired contrasts and deadline from archived raw bits."""
from pathlib import Path
import csv
import json
import numpy as np

HERE = Path(__file__).resolve().parent
B = HERE.parent / "experiment_b"

def rows(name):
    with (B / name).open(newline="") as f:
        return list(csv.DictReader(f))

def main():
    contrasts = rows("contrasts.csv")
    deadlines = rows("deadlines.csv")
    max_error = 0
    max_deadline_error = 0
    checked = 0
    deadline_checks = 0
    reference = json.loads((HERE / "reference.json").read_text())
    endpoint_scale = reference["nominal"]["0"]["maxLandingAtZero"]
    for tol in (.035, .05, .075):
        raw = np.load(B / f"paired_{tol}.npz")
        z, side, goal = (raw[k] for k in ("z","side","goal"))
        def mask(pop):
            if pop != "mix":
                return np.abs(goal)==float(pop)
            return np.isin(np.abs(goal), (.10, .30)) if tol==.05 else np.ones(len(goal),dtype=bool)
        def hits(arm):
            return np.unpackbits(raw[arm], axis=1, count=len(goal)).astype(np.int8)
        for row in contrasts:
            if float(row["tol"]) != tol: continue
            hit = hits(row["arm"])
            sel, ref = map(int, (row["selected"], row["against"]))
            sub = mask(row["pop"])
            delta = (hit[sel]-hit[ref])[sub].reshape(-1,4096)
            # Equal fixed weights for distinct instructions, random trajectories within each.
            stderr = np.sqrt(np.sum(np.var(delta,axis=1,ddof=1)/4096)) / len(delta)
            estimate = delta.mean()
            outputs=[hit[sel,sub].mean(),estimate,estimate-1.96*stderr,estimate+1.96*stderr]
            max_error = max(max_error,*[abs(float(row[key])-x) for key,x in zip(("U","delta","lower","upper"),outputs)])
            checked += 1
        for row in deadlines:
            if float(row["tol"]) != tol: continue
            r = int(row["reference"])
            sub = mask(row["pop"])
            if row["stratum"]=="wrong_sign_good_endpoint":
                baseline = endpoint_scale*z[:,1]
                if row["arm"]=="goal_prior":
                    # a0 from the published fixed-start schedule, not the intervention alpha.
                    baseline += goal*(1-4*endpoint_scale*np.sqrt(.003880999283865094))
                sub &= (side*z[:,0]<0) & (np.abs(baseline-goal)<=tol)
            scores = hits(row["arm"])[:,sub].mean(1)
            after = np.maximum.accumulate(scores[::-1])[::-1] <= scores[r]-.05
            idx = np.flatnonzero(after & (np.arange(len(scores))>r))
            j = int(idx[0]) if len(idx) else -1
            assert int(row["n"])==sub.sum()
            expected = int(row["loss"]) if row["loss"] else -1
            max_deadline_error=max(abs(expected-j),max_deadline_error)
            deadline_checks+=1
    report=dict(paired_contrasts=checked,max_error=max_error,deadline_checks=deadline_checks,max_index_difference=max_deadline_error)
    (HERE/"paired_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report)
    assert max_error<1e-12 and max_deadline_error==0

if __name__ == "__main__":
    main()
