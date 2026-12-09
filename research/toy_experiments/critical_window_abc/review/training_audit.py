"""Compute paired seed-level C metrics from completed per-run logs, not summary tables.

Bootstrapping evaluation trajectories is inappropriate for training differences.
For five complete paired seeds report raw deltas, t interval (model-dependent),
and exhaustive paired sign randomization as a sensitivity (exchangeability).
"""
from pathlib import Path
import csv
import itertools
import json
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
C = HERE.parent / "experiment_c"

def paired(x):
    x = np.asarray(x,dtype=float)
    mu = x.mean()
    half = t.ppf(.975,len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
    signs = np.array(list(itertools.product((-1,1),repeat=len(x))))
    p = np.mean(np.abs(np.mean(signs*x,axis=1))>=abs(mu)-1e-14)
    return dict(deltas=x.tolist(), mean=mu, low=mu-half, high=mu+half, p_randomization=p)

def read(path, threshold):
    meta = json.loads((path/"final.json").read_text())
    with (path/"curve.csv").open(newline="") as f: rows=list(csv.DictReader(f))
    n, y, clock = (np.array([float(row[key]) for row in rows]) for key in ("n","J","training_sec"))
    updates = np.array([int(row["updates"]) for row in rows])
    queries = np.array([int(row["reward_queries"]) for row in rows])
    assert np.array_equal(n,np.arange(0,meta["horizon"]+1,1024))
    assert np.array_equal(updates,np.maximum(n-1024,0)*meta["ratio"])
    assert np.array_equal(n,queries)
    assert np.all(np.isfinite(y)) and not np.any(np.diff(clock)<0)
    assert len(meta["untouched"]["by_task"]) == 8
    idx = np.flatnonzero((y[:-1]>=threshold)&(y[1:]>=threshold))
    i=int(idx[0]) if len(idx) else len(y)-1
    early=n<=16384
    return dict(area=np.trapezoid(y[early],n[early])/16384, final_checkpoint=y[-1],
                final_new=meta["untouched"]["J"],
                final_transfer_narrow=meta["held_out"]["0.035"]["J"],
                final_transfer_wide=meta["held_out"]["0.075"]["J"],
                through_at_32k=y[n==32768][0], crossed=bool(len(idx)),
                restricted_labels=int(n[i]), restricted_seconds=clock[i],
                total_training_seconds=clock[-1],counts=n,clock=clock,J=y)

def main():
    thresholds = json.loads((C/"threshold.json").read_text())
    seeds=thresholds["seeds"]["training"]
    pairs = [(0,2,"native1_raw",32768,1,"primary"),(0,6,"native1_raw",32768,1,"secondary"),
             (0,11,"native1_raw",32768,1,"secondary"),(2,11,"native1_raw",32768,1,"secondary"),(0,2,"native1_raw",65536,2,"primary"),
             (0,2,"physical0.25_raw",32768,1,"primary"),(0,2,"physical0.5_raw",32768,1,"primary")]
    out = {}
    for k0,k1,arm,n,h,group in pairs:
        key=f"{k1}-{k0}_{arm}_n{n}_u{h}"
        records=[]
        for s in seeds:
            paths=[C/"runs"/f"cpu_k{k}_s{s}_{arm}_n{n}_u{h}" for k in [k0,k1]]
            if not all((p/"final.json").exists() for p in paths):
                break
            records.append([read(p,thresholds["groups"][group]["threshold"]) for p in paths])
        if len(records)!=len(seeds):
            out[key]=dict(complete=False,paired_available=len(records),required=len(seeds))
            continue
        contrast={metric:paired([b[metric]-a[metric] for a,b in records])
                  for metric in ("area","final_checkpoint","final_new","through_at_32k",
                                 "final_transfer_narrow","final_transfer_wide","total_training_seconds")}
        # Thresholds in physical control arms are native thresholds; without
        # separate feasibility checks they are not primary evidence of learning.
        if arm.startswith("native"):
            contrast.update({metric:paired([b[metric]-a[metric] for a,b in records])
                             for metric in ("restricted_labels","restricted_seconds")})
            contrast["threshold_reached"] = [[int(a["crossed"]),int(b["crossed"])] for a,b in records]
            contrast["restricted_labels_by_arm"] = [[a["restricted_labels"],b["restricted_labels"]] for a,b in records]
        # Common within-pair training time. Interpolate for comparison (not a new evaluation).
        contrast["common_train_clock_final"]=paired([
            np.interp(min(a["clock"][-1],b["clock"][-1]),b["clock"],b["J"])
            - np.interp(min(a["clock"][-1],b["clock"][-1]),a["clock"],a["J"]) for a,b in records])
        matched_auc=[]
        for a,b in records:
            cutoff=min(r["clock"][r["counts"]==16384][0] for r in (a,b))
            # Common support and the union of both methods' piecewise-linear knots.
            ts=np.unique(np.r_[0,a["clock"],b["clock"],cutoff]); ts=ts[ts<=cutoff]
            sa,sb=[np.interp(ts,r["clock"],r["J"]) for r in (a,b)]
            matched_auc.append(np.trapezoid(sb-sa,ts)/cutoff)
        contrast["early_area_equal_seconds"]=paired(matched_auc)
        out[key]=dict(complete=True,paired_available=len(records),**contrast)
    # Stress tests against the corresponding nominal seed/action time, so a
    # pooled precision difference cannot be mistaken for a training effect.
    for k,arm,n,h,tag in ((0,"native1_raw",65536,2,"strong"),(2,"native1_raw",65536,2,"strong"),
                          (0,"native1_omit",32768,1,"omit_seed")):
        my_key=f"{tag}_vs_nominal_raw_k{k}"
        rec=[]
        for seed in seeds:
            paths=[C/"runs"/f"cpu_k{k}_s{seed}_{suffix}" for suffix in
                   ("native1_raw_n32768_u1",f"{arm}_n{n}_u{h}")]
            if all((p/"final.json").exists() for p in paths):
                rec.append([read(p,thresholds["groups"]["primary"]["threshold"]) for p in paths])
        out[my_key]=dict(complete=len(rec)==len(seeds),paired_available=len(rec),required=len(seeds))
        if len(rec)==len(seeds):
            for metric in ("through_at_32k","area","final_new","final_transfer_narrow","final_transfer_wide"):
                out[my_key][metric]=paired([b[metric]-a[metric] for a,b in rec])
    (HERE/"training_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print({key:val["complete"] for key,val in out.items()})

if __name__=="__main__":
    main()
