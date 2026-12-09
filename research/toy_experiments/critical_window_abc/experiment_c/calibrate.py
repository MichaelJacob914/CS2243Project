"""Privileged witness, isolated from reward-only learning. Run before smoke/curves."""
import csv
import json
import numpy as np
import torch
from environment import Decoder, SEEDS, make_contexts, success
from learner import Actor
from train import ROOT, configure

STEPS = (0, 2, 6, 11)


def oracle_commands(dec, obs, prepared):
    # Reproduce the interior witness of trajectory_pilot.sampler_check: route at
    # side extremum, endpoint midpoint of the aperture/box intersection (if it
    # is empty, clamp to the nearest feasible box edge).
    c = prepared[:, 2:]
    target, tol = obs[:, 1] * .25, obs[:, 4] * .05
    j = dec.grid.suffix_e[dec.k]
    lo = torch.maximum((target - tol)/(.25*j), c[:, 1] - dec.s)
    hi = torch.minimum((target + tol)/(.25*j), c[:, 1] + dec.s)
    w_e = ((lo + hi)/2 - c[:, 1]) / dec.s
    return torch.stack((obs[:, 0], w_e.clamp(-1,1)), dim=-1)


def calibration():
    src = ROOT.parent.parent / "trajectory_pilot" / "curves.csv"
    with src.open() as f:
        rows = list(csv.DictReader(f))
    results = {}
    anchor = make_contexts(SEEDS["lower_anchor"],4096,balanced=True)
    fit = make_contexts(SEEDS["witness_fit"],32768)
    test = make_contexts(SEEDS["witness_test"],4096,balanced=True)
    for k in STEPS:
        dec = Decoder(k, "cpu")
        prep = dec.prepare(anchor)
        j0 = []
        for seed in SEEDS["training"]:
            configure(seed)
            actor = Actor(7)
            with torch.no_grad():
                j0.append(success(anchor, dec.decode(prep, actor(anchor,True))).mean().item())
        fit_cmd = oracle_commands(dec, fit, dec.prepare(fit))
        configure(SEEDS["witness_fit"])
        witness_actor = Actor(7)
        opt = torch.optim.Adam(witness_actor.parameters(), lr=3e-4)
        # Fixed fit budget, not validation-adaptive. Witness never provides
        # actions/weights/targets to any reward-only learner.
        for _ in range(2048):
            ix = torch.randint(len(fit),(256,))
            loss = (witness_actor(fit[ix],True) - fit_cmd[ix]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            achieved = success(test,dec.decode(dec.prepare(test),witness_actor(test,True))).mean().item()
        u = float(np.mean([float(row["U"]) for row in rows if row["grid"]=="20" and
                     int(row["k"])==k and row["arm"]=="native" and float(row["target"]) in (.1,.3)]))
        results[k] = dict(ceiling=u, untrained=j0, base=success(anchor,dec.base(prep)).mean().item(),
                          witness=achieved)
    groups = {}
    for name, steps in (("primary",(0,2)),("secondary",STEPS)):
        lower = max(max(max(results[k]["untrained"]),results[k]["base"]) for k in steps)
        upper = min(results[k]["ceiling"] for k in steps)
        threshold = (upper+lower)/2
        groups[name] = dict(steps=steps, lower=lower, upper=upper, threshold=threshold,
                            headroom_pass=upper-lower>=.04,
                            witness_pass=all(results[k]["witness"]>=threshold for k in steps))
    dest=ROOT/"threshold.json"
    payload=json.dumps(dict(seeds=SEEDS,by_step=results,groups=groups),indent=2)
    if dest.exists():
        if json.loads(dest.read_text()) != json.loads(payload):
            raise ValueError(f"Recalibration disagrees with the frozen {dest}; not overwriting.")
    else:
        dest.write_text(payload)


if __name__ == "__main__":
    calibration()
