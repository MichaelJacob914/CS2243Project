"""Balanced four-worker CPU queue. Resumable single-job checkpoints and status."""
import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

from environment import SEEDS
from train import ROOT, run


def jobs(stage):
    for seed in SEEDS["training"]:
        if stage == "nominal":
            arms = [(k, "native", 1., "raw", 32768, 1) for k in (0,2,6,11)]
        elif stage == "strong":
            arms = [(k, "native", 1., "raw", 65536, 2) for k in (0,2)]
        elif stage == "physical":
            arms = [(k, "physical", h, "raw", 32768, 1) for h in (.25,.50) for k in (0,2)]
        elif stage == "omission":
            arms = [(0, "native", 1., "omit", 32768, 1)]
        elif stage == "crossed":
            arms = [(k,"native",1.,mode,32768,1) for mode in ("duplicate","prefix") for k in (0,2)]
        else:
            with (ROOT.parent/"experiment_b"/"rms.csv").open() as f:
                scales={int(r["k"]):float(r["matched"]) for r in csv.DictReader(f)}
            import math
            if not all(math.isfinite(scales[k]) for k in (0,2)):
                return
            arms = [(k, "native", scales[k], "raw",32768,1) for k in (0,2) if scales[k]!=1.]
        for k, arm, bound, mode, horizon, ratio in arms:
            yield dict(k=k, seed=seed, arm=arm, bound=bound,mode=mode,
                       horizon=horizon,ratio=ratio,device="cpu")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stages", nargs="+", choices=["nominal","strong","physical","omission","matched","crossed"])
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    os.environ["OMP_NUM_THREADS"]="1"
    os.environ["MKL_NUM_THREADS"]="1"
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    for stage in args.stages:
        configs=list(jobs(stage))
        status=dict(stage=stage,workers=args.workers,total=len(configs),done=[])
        statusfile=ROOT/f"queue_{stage}.json"
        statusfile.write_text(json.dumps(status,indent=2))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures={pool.submit(run,**config):config for config in configs}
            for future in as_completed(futures):
                result=future.result()
                print(stage,result["seed"],result["k"],result["wall_sec"],flush=True)
                status["done"].append(futures[future])
                tmp=statusfile.with_suffix(".tmp")
                tmp.write_text(json.dumps(status,indent=2))
                os.replace(tmp,statusfile)
