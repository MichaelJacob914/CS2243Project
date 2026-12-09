"""Reuse C's unmodified entire reward-only training loop; replace only its seven-wide observation."""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[var]="1"

import json
from concurrent.futures import ProcessPoolExecutor
from ecoordinates import E,C,SEEDS,selected,PrefixCoordinates
import train as original


def single(args):
    k,seed=args
    # The original runner's "raw" mode allocates exactly seven features. All
    # feature calls (collection, replay, distillation, and evaluation) use this transform.
    original.ROOT=E
    original.FeatureMap=PrefixCoordinates
    result=original.run(k,seed,"native",1.,"raw",32768,1,"cpu")
    name=f"cpu_k{k}_s{seed}_native1_raw_n32768_u1"
    result.update(representation="prefix_replaces_z",feature_step=selected(),source_runner_mode="raw")
    (E/"runs"/name/"final.json").write_text(json.dumps(result,indent=2))
    return k,seed,result["training_sec"]


def main():
    gates=json.loads((E/"thresholds.json").read_text())
    assert set(gates["groups"])=={"all","easy"} # invalid gates disable timing metrics, not training
    jobs=[(k,s) for s in SEEDS["training"] for k in (0,selected())]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for result in pool.map(single,jobs):
            print(result,flush=True)


if __name__=="__main__":
    main()
