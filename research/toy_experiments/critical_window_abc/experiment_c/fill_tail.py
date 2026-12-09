"""Use the last two otherwise idle strong-stage slots for already-queued pairs."""
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from queue_jobs import jobs
from train import ROOT, run


if __name__=="__main__":
    source=ROOT/"queue_strong.json"
    while len(json.loads(source.read_text())["done"])<8:
        time.sleep(15)
    if (ROOT/"queue_physical.json").exists():
        raise SystemExit("Physical phase already active; no sidecar needed.")
    first=list(jobs("physical"))[:4]
    completed=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for pair in (first[:2],first[2:]):
            # Two active strong jobs should each have substantially *more*
            # optimizer work remaining than one nominal fit. Never risk
            # overlapping the serial queue's handoff to the physical stage.
            late=list((ROOT/"runs").glob("cpu_k*_s2243204_native1_raw_n65536_u2/curve.csv"))
            if len(late)!=2:
                break
            last=[]
            for f in late:
                with f.open() as fp:
                    last.append(int(list(csv.DictReader(fp))[-1]["n"]))
            if max(last)>40000 or (ROOT/"queue_physical.json").exists():
                break
            pending=[pool.submit(run,**job) for job in pair]
            for job,future in zip(pair,pending):
                result=future.result()
                completed.append(dict(job=job,wall_sec=result["wall_sec"]))
            print("Joined matched physical pair", pair[0]["bound"], flush=True)
    (ROOT/"idle_slot_fits.json").write_text(json.dumps(completed,indent=2))
