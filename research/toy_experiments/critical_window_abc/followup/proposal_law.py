"""Marginal and conditional success of D's fixed collection proposals, not a learner."""
import csv
from pathlib import Path
import sys

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiment_b"))
from oracle import cutoff, p


def calculate():
    grid = p.Grid(20)
    k = 6
    s = np.sqrt(1-grid.a[k])
    beta = np.sqrt(grid.a[k]*grid.a[k-1])*grid.prefix_e[k-1]
    route_edge = p.inverse(lambda x: grid.route(x,k,20),p.R_MIN)
    J = grid.suffix_e[k]
    results = []
    # Work in task-signed coordinates. The two centers remain independent;
    # integrate over commands, pulling each event back to normal-seed space.
    rng=np.random.default_rng(2243710)
    zs=rng.normal(size=(2,131072))
    centers=grid.center(zs[0],k,True),beta*zs[1]
    for mag in (.1,.3):
        lo,hi=(mag-.05)/(.25*J),(mag+.05)/(.25*J)
        for law,lower,upper in [("uniform",-1.,1.),("directed",.75,1.)]:
            def integrate(n):
                x,weights=leggauss(n)
                commands=(lower+upper)/2+(upper-lower)*x/2
                pr=np.array([ndtr(-cutoff(grid,k,route_edge-s*w,True)) for w in commands])
                pe=ndtr((hi-s*commands)/beta)-ndtr((lo-s*commands)/beta)
                return np.dot(weights,pr)*np.dot(weights,pe)/4
            joint=integrate(64)
            assert abs(joint-integrate(32))<2e-9
            route_any=ndtr(-cutoff(grid,k,route_edge-s*upper,True))
            endpoint_any=ndtr((hi-s*lower)/beta)-ndtr((lo-s*upper)/beta)
            possible=route_any*endpoint_any
            # Direct execution: evaluate one sampled command per new seed.
            w=rng.uniform(lower,upper,size=zs.shape)
            route=grid.route(centers[0]+s*w[0],k,20)>p.R_MIN
            endpoint=abs(.25*J*(centers[1]+s*w[1])-mag)<=.05
            empirical=np.mean(route&endpoint)
            assert abs(empirical-joint)<5*np.sqrt(joint*(1-joint)/len(route))
            results.append(dict(k=k,mag=mag,law=law,used_as_directed_treatment=(law=="directed" and mag==.3),
                                random_joint=joint,attainable_on_proposal_support=possible,
                                mean_hit_given_reachable=joint/possible,
                                mc_n=len(route),mc_joint=empirical))
    with (HERE/"proposal_law.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__=="__main__":
    calculate()

