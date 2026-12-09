"""Factorial transfer of archived actors. Run from any working directory."""
import csv
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ndtr
from scipy.stats import t as student
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
sys.path.insert(0, str(STUDY / "experiment_c"))
sys.path.insert(0, str(STUDY / "experiment_b"))
from environment import Decoder, SEEDS, make_contexts
from learner import Actor
from oracle import cutoff, p

STEPS = (0, 2, 6, 11)
WIDTH = (.25, .375)
HEIGHT = (.35, .40)
TARGETS = ((.10, .30), (.20, .35))
TOL = (.035, .05, .075)
N = 4096
BANK_SEED = 2243701


def save(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


@lru_cache(None)
def model(seed, k):
    directory = STUDY / "experiment_c" / "runs" / f"cpu_k{k}_s{seed}_native1_raw_n32768_u1"
    net = Actor(7)
    net.load_state_dict(torch.load(directory / "models_32768.pt", weights_only=True,
                                   map_location="cpu")["actor"])
    return net.eval()


def summarize(seed_data):
    return {key: np.mean([s[key] for s in seed_data]) for key in (
        "route", "endpoint", "joint", "oracle_route", "oracle_endpoint", "oracle_joint",
        "bank_oracle", "shortfall", "rescore_nominal", "geometry_input_effect")}


def rate_diff(x):
    half = student.ppf(.975, len(x)-1) * np.std(x, ddof=1) / np.sqrt(len(x))
    return {"mean": np.mean(x), "lower": np.mean(x)-half, "upper": np.mean(x)+half}


@torch.no_grad()
def evaluate():
    torch.set_num_threads(1)
    rows, means, effects = [], [], []
    # Same ordered signed tasks and Gaussian draws in every cell, not reseeded per actor.
    for k in STEPS:
        dec = Decoder(k, "cpu")
        grid = dec.grid
        seed_results = {}
        for d,b,mags,tol in product(WIDTH, HEIGHT, TARGETS, TOL):
            obs = make_contexts(BANK_SEED, N, balanced=True, geometry=(d,b,tol), magnitudes=mags)

            side = obs[:, 0].numpy()
            # Evaluate in physical goal coordinates; avoid treating float32 input rounding as extra reach.
            goal = np.repeat([sign*mag for _ in (-1,1) for mag in mags for sign in (-1,1)], N)
            zr,ze = obs[:, -2:].numpy().T.astype(float)
            J = grid.suffix_e[k]
            beta = np.sqrt(grid.a[k]*grid.a[k-1])*grid.prefix_e[k-1] if k else 0.
            boundary = p.inverse(lambda x: grid.route(x, k, grid.K), b/(.8*(1-d)))
            route_cut = cutoff(grid,k,boundary-dec.s,True)
            qr = ndtr(-route_cut)
            route_ok = side*zr > route_cut
            lo,hi = (goal-tol)/(.25*J)-dec.s, (goal+tol)/(.25*J)+dec.s
            end_ok = (beta*ze>=lo)&(beta*ze<=hi)
            qe = (ndtr(hi/beta)-ndtr(lo/beta)) if beta else ((lo<=0)&(hi>=0)).astype(float)
            nominal = obs.clone()
            nominal[:, 2:5] = 1.  # Give the correct new goal, but the original obstacle/tolerance.
            for seed in SEEDS["training"]:
                net = model(seed,k)
                def execute(inputs):
                    command = net(inputs,deterministic=True).numpy().astype(float)
                    center_r = grid.center(zr,k,True)
                    r = grid.route(center_r+dec.s*command[:,0],k,grid.K)
                    e = J*(beta*ze+dec.s*command[:,1])
                    return side*r > b/(.8*(1-d)), abs(.25*e-goal)<=tol
                r,e = execute(obs)
                fixed_r,fixed_e = execute(nominal)
                hit = r&e
                assert not (r&~route_ok).any() and not (e&~end_ok).any()
                fixed = fixed_r&fixed_e
                stratum = []
                for j in range(8):
                    sl = slice(j*N,(j+1)*N)
                    joint = hit[sl].mean()
                    u = qr*qe[sl][0]
                    row = dict(k=k,seed=seed,d=d,b=b,goals="original" if mags==TARGETS[0] else "changed",
                        tol=tol,side=int(side[j*N]),goal=goal[j*N],paths=N,route=r[sl].mean(),
                        endpoint=e[sl].mean(),joint=joint,oracle_route=qr,oracle_endpoint=qe[j*N],
                        oracle_joint=u,bank_oracle=(route_ok[sl]&end_ok[sl]).mean(),shortfall=u-joint,
                        rescore_nominal=fixed[sl].mean(),geometry_input_effect=joint-fixed[sl].mean())
                    rows.append(row)
                    stratum.append(row)
                seed_results[seed,d,b,mags,tol] = summarize(stratum)
        for d,b,mags,tol in product(WIDTH,HEIGHT,TARGETS,TOL):
            data = [seed_results[s,d,b,mags,tol] for s in SEEDS["training"]]
            meta = dict(k=k,d=d,b=b,goals="original" if mags==TARGETS[0] else "changed",tol=tol)
            means.append(dict(**meta,**summarize(data),seed_sd=np.std([s["joint"] for s in data],ddof=1)))
        origin=(WIDTH[0],HEIGHT[0],TARGETS[0],.05)
        obstacle=(WIDTH[1],HEIGHT[1],TARGETS[0],.05)
        target=(WIDTH[0],HEIGHT[0],TARGETS[1],.05)
        both=(WIDTH[1],HEIGHT[1],TARGETS[1],.05)
        contrasts = {
            "width_only":[((WIDTH[1],*origin[1:]),1),(origin,-1)],
            "height_only":[((WIDTH[0],HEIGHT[1],*origin[2:]),1),(origin,-1)],
            "obstacle_only":[(obstacle,1),(origin,-1)],"targets_only":[(target,1),(origin,-1)],
            "combined":[(both,1),(origin,-1)],
            "obstacle_x_target":[(both,1),(obstacle,-1),(target,-1),(origin,1)],
            "narrow_only":[((*origin[:3],.035),1),(origin,-1)],
            "wide_only":[((*origin[:3],.075),1),(origin,-1)]}
        for name,terms in contrasts.items():
            for key in ("joint","shortfall","oracle_joint","route","endpoint","geometry_input_effect"):
                deltas=[sum(w*seed_results[(s,*cfg)][key] for cfg,w in terms) for s in SEEDS["training"]]
                effects.append(dict(k=k,contrast=name,metric=key,**rate_diff(deltas),
                                    **{f"seed_{s}":v for s,v in zip(SEEDS["training"],deltas)}))
    save("by_seed_and_task.csv",rows)
    save("cells.csv",means)
    save("paired_effects.csv",effects)
    plot(means)


def plot(means):
    labels = ["Training geometry","Wider obstacle","Taller obstacle","Both obstacle changes",
              "New targets only","Obstacle + targets","All changes: tight","All changes: loose"]
    cells = [(.25,.35,"original",.05),(.375,.35,"original",.05),(.25,.40,"original",.05),
             (.375,.40,"original",.05),(.25,.35,"changed",.05),(.375,.40,"changed",.05),
             (.375,.40,"changed",.035),(.375,.40,"changed",.075)]
    lookup={(r["k"],r["d"],r["b"],r["goals"],r["tol"]):r for r in means}
    fig,axes=plt.subplots(1,3,figsize=(9,4.4),sharey=True,layout="constrained")
    for ax,key,title in zip(axes,["joint","oracle_joint","shortfall"],["Learned success","Attainable success","Attainable − learned"]):
        values=np.array([[lookup[(k,*cell)][key]*100 for k in STEPS] for cell in cells])
        ax.imshow(values,aspect="auto",vmin=0,vmax=65,cmap="Blues")
        for i,j in np.ndindex(values.shape):
            ax.text(j,i,f"{values[i,j]:.1f}",ha="center",va="center",
                    color="white" if values[i,j]>37 else "black",fontsize=8)
        ax.set(xticks=range(4),xticklabels=STEPS,yticks=range(len(labels)),yticklabels=labels,
               xlabel="Action step",title=title+" (%)")
    for ext in ("png","pdf"):
        fig.savefig(HERE/f"factorial.{ext}",dpi=190)
    plt.close(fig)


if __name__=="__main__":
    evaluate()

