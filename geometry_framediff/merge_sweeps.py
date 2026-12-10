"""Merge results/geometry_framediff/sweep_<goal>.json (one per stage 2 job) into sweep.json + sweep.png.
Run:  python -I geometry_framediff/merge_sweeps.py --results results/geometry_framediff"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xdomain import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
a = ap.parse_args()
parts = [json.load(open(os.path.join(a.results, f))) for f in ("sweep_rg.json", "sweep_helix.json")
         if os.path.exists(os.path.join(a.results, f))]
if not parts:
    sys.exit("no sweep_<goal>.json yet")
goals, rows, meta = {}, [], dict(parts[0]["meta"])
meta["matched_frontier"], meta["scales"], meta["seconds"] = {}, {}, 0.0
for p in parts:
    goals.update(p["goals"])
    rows += p["rows"]
    meta["matched_frontier"].update(p["meta"]["matched_frontier"])
    meta["scales"].update({g: p["meta"]["scales"][g] for g in p["goals"]})
    meta["seconds"] += p["meta"]["seconds"]
payload = C.sweep_payload(parts[0]["domain"], parts[0]["model"], parts[0]["n_steps"], goals, rows, meta)
C.save_json(os.path.join(a.results, "sweep.json"), payload)
C.plot_sweep(payload, os.path.join(a.results, "sweep.png"))
print("merged goals:", list(goals))
