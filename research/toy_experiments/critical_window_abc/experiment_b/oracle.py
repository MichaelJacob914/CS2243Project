"""Paired finite-grid oracle and endpoint counterfactuals. No controller training."""
from pathlib import Path
import sys
import csv

import numpy as np
from scipy.special import ndtr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "trajectory_pilot"))
import pilot as p

N = 4096
MAG = p.TARGETS


def save(name, rows):
    with (HERE / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def bank(seed, mags):
    rng = np.random.default_rng(seed)
    tasks = np.array([(d, s*g) for g in mags for s in [-1, 1] for d in [-1, 1]])
    d, goal = np.repeat(tasks, N, axis=0).T
    z = rng.normal(size=(len(d), 2))
    perm = np.concatenate([j*N + rng.permutation(N) for j in range(len(tasks))])
    return z, d, goal, perm


def paired(x, y):
    diff = (x.astype(float)-y).reshape(-1, N)
    half = 1.96*np.sqrt(np.mean(diff.var(1, ddof=1))/(diff.size))
    return diff.mean(), diff.mean()-half, diff.mean()+half


def cutoff(grid, k, value, native):
    f = lambda x: grid.center(x, k, native)
    if native and not k:
        return -np.inf if value < 0 else np.inf
    if value <= f(-12.):
        return -np.inf
    if value >= f(12.):
        return np.inf
    return p.inverse(f, value)


def analyze(grid, bank_data, dwidth, height, tol, arms, details, rms):
    z, side, goal, perm = bank_data
    r,e = z.T
    clearance = height/(.8*(1-dwidth))
    r0 = grid.route(r,0,grid.K)
    base_landing = .25*grid.prefix_e[-1]*e
    good_r = side*r0 > clearance
    good_e = abs(base_landing-goal) <= tol
    success = {}
    rows, strata = [], []
    for k,a in enumerate(grid.a):
        t = p.inverse(lambda x:grid.route(x,k,grid.K),clearance)
        s = np.sqrt(1-a) if k else 1.
        J = grid.suffix_e[k]
        beta = np.sqrt(a*grid.a[k-1])*grid.prefix_e[k-1] if k else 0.
        retained = grid.center(r,k,True)
        prefix = grid.center(r,k,False)
        for arm in arms:
            native = arm not in ('physical25','physical50','kick')
            h = {'physical25':.25,'physical50':.50}.get(arm,s)
            if arm=='rms':
                if not np.isfinite(rms[k]):
                    continue
                h *= rms[k]
            slope = beta if native else grid.prefix_e[k]
            cr = retained if native else prefix
            ce = slope*e
            offset = np.zeros_like(e)
            if arm=='zero':
                ce = np.zeros_like(e)
                slope = 0.
            if arm=='permute':
                ce = ce[perm]
            if arm=='goal_prior':
                # Translate forward marginals by sqrt(a)*mu, but start from actual N(0,I).
                mu = goal/.25
                offset = mu*(1/J - np.sqrt(grid.a[0])*beta)
                if not k:
                    offset -= np.sqrt(a)*mu
                ce = ce + offset
            lo = (goal-tol)/(.25*J)
            hi = (goal+tol)/(.25*J)
            route = side*cr+h > t
            end = (ce+h>=lo)&(ce-h<=hi)
            baseline = base_landing
            if arm=='goal_prior':
                baseline = base_landing + goal*(1-grid.prefix_e[-1]*np.sqrt(grid.a[0]))
            baseline_end = abs(baseline-goal)<=tol
            joint = route & end
            if arm=='pass':
                joint |= good_r & baseline_end
            success.setdefault(arm,[]).append(joint)
            if not details:
                continue
            route_prob = ndtr(-cutoff(grid,k,t-h,native))
            # Closest feasible landing to the original path; route extremum maximizes clearance.
            lower, upper = np.maximum(ce-h,lo), np.minimum(ce+h,hi)
            ye = np.clip(np.clip(baseline/(.25*J),lower,upper),ce-h,ce+h)
            landing = .25*J*ye
            if arm=='pass':
                passed = good_r & baseline_end
                landing = np.where(passed,baseline,landing)
            for mag in np.unique(abs(goal)):
                ix = abs(goal)==mag
                if slope:
                    ep = np.mean(ndtr((hi[ix]+h-offset[ix])/slope)-ndtr((lo[ix]-h-offset[ix])/slope))
                else:
                    ep = end[ix].mean()
                rp = route_prob
                joint_exact = rp*ep
                if arm=='pass':
                    native_ep = ep
                    base_cut = p.inverse(lambda x:grid.route(x,0,grid.K),clearance)
                    rp = ndtr(-min(base_cut,cutoff(grid,k,t-h,native)))
                    blo = (goal[ix]-tol)/(.25*grid.prefix_e[-1])
                    bhi = (goal[ix]+tol)/(.25*grid.prefix_e[-1])
                    base_ep = ndtr(bhi)-ndtr(blo)
                    if slope:
                        elo, ehi = (lo[ix]-h)/slope, (hi[ix]+h)/slope
                        overlap = np.maximum(0.,ndtr(np.minimum(ehi,bhi))-ndtr(np.maximum(elo,blo)))
                        ep += np.mean(base_ep-overlap)
                    elif not ep:
                        ep = base_ep.mean()
                    # Union of two feasible rectangles, not the product of union marginals.
                    base_rp = ndtr(-base_cut)
                    joint_exact += (base_rp*base_ep.mean()
                                    - min(base_rp,route_prob)*(native_ep+base_ep.mean()-ep))
                base = (good_r & baseline_end)[ix].mean()
                rows.append(dict(k=k,t=grid.times[k],arm=arm,d=dwidth,b=height,tol=tol,mag=mag,
                                 route=rp,endpoint=ep,joint_exact=joint_exact,
                                 joint_paired=joint[ix].mean(),base=base,n=ix.sum()))
                for route_ok,end_ok in [(False,True),(False,False),(True,True),(True,False)]:
                    sub = ix & (good_r==route_ok) & (baseline_end==end_ok)
                    strata.append(dict(k=k,arm=arm,d=dwidth,b=height,tol=tol,mag=mag,base_route=route_ok,
                                       base_end=end_ok,n=sub.sum(),joint=joint[sub].mean(),end=(abs(landing[sub]-goal[sub])<=tol+1e-14).mean(),
                                       landing_shift=np.abs(landing[sub]-baseline[sub]).mean()))
    return success, rows, strata


def calibrate(grid):
    rng = np.random.default_rng(2243103)
    r,e = rng.normal(size=(2,N))
    v,w = rng.uniform(-1,1,(2,N))
    base = p.trajectory(np.column_stack((grid.route(r,0,grid.K),grid.prefix_e[-1]*e)))
    rows, scales = [], []
    for k,a in enumerate(grid.a):
        cr = grid.center(r,k,True)
        ce = np.sqrt(a*grid.a[k-1])*grid.prefix_e[k-1]*e if k else np.zeros_like(e)
        s = np.sqrt(1-a) if k else 1.
        def rms(gamma):
            coeff = np.column_stack((grid.route(cr+s*gamma*v,k,grid.K),grid.suffix_e[k]*(ce+s*gamma*w)))
            return np.sqrt(np.mean(np.sum((p.trajectory(coeff)-base)**2,axis=-1)))
        gammas = np.linspace(0,1,33)
        vals = np.array([rms(g) for g in gammas])
        if not k:
            target = vals[-1]
        candidates = np.flatnonzero((vals[:-1]-target)*(vals[1:]-target)<=0)
        match = p.brentq(lambda g:rms(g)-target,*gammas[candidates[0]:candidates[0]+2]) if len(candidates) else np.nan
        scales.append(match)
        rows.extend(dict(k=k,gamma=g,rms=r,target=target,matched=match) for g,r in zip(gammas,vals))
    save("rms.csv",rows)
    return scales


def main():
    grid=p.Grid(20)
    scales=calibrate(grid)
    allrows, allstrata, summary, deadlines = [],[],[],[]
    chosen, reference = {},{}
    for d,b,tol,mags in [(.25,.35,.05,MAG),(.375,.40,.035,(.2,.35)),(.375,.40,.075,(.2,.35))]:
        nominal=d==.25
        arms = ['native','kick','physical25','physical50','zero','permute','goal_prior','pass','rms'] if nominal else ['native']
        final=bank(2243102 if nominal else 2243104,mags)
        values,rows,strata=analyze(grid,final,d,b,tol,arms,True,scales)
        np.savez_compressed(HERE/f"paired_{tol}.npz",z=final[0],side=final[1],goal=final[2],
                            perm=final[3],**{arm:np.packbits(hits,axis=1) for arm,hits in values.items()})
        allrows.extend(rows)
        allstrata.extend(strata)
        if nominal:
            validation=bank(2243101,mags)
            val,_,_=analyze(grid,validation,d,b,tol,arms,False,scales)
        for arm,curves in values.items():
            if len(curves)!=grid.K:
                continue
            populations = [(str(g),[g]) for g in mags]+[('mix',[.10,.30] if nominal else mags)]
            for label,group in populations:
                mask=np.isin(abs(final[2]),group)
                if nominal:
                    vm=np.isin(abs(validation[2]),group)
                    vv=[c[vm].mean() for c in val[arm]]
                    chosen[arm,label]=int(np.argmax(vv[1:-1])+1)
                    reference[arm,label]=int(np.argmax(vv))
                key=(arm,label if nominal else 'mix')
                k=chosen[key]
                ref=reference[key]
                u=np.array([c[mask].mean() for c in curves])
                for j in sorted({0,k-1,k+1,grid.K-1}):
                    gain,low,high=paired(curves[k][mask],curves[j][mask])
                    summary.append(dict(d=d,b=b,tol=tol,pop=label,arm=arm,selected=k,against=j,
                                        U=u[k],delta=gain,lower=low,upper=high))
                # Conditional rescue concerns the opposite base sign, including collisions.
                zr,ze=final[0].T
                baseline=.25*grid.prefix_e[-1]*ze
                if arm=='goal_prior':
                    baseline=baseline+final[2]*(1-grid.prefix_e[-1]*np.sqrt(grid.a[0]))
                wrong_good=(final[1]*zr<0)&(abs(baseline-final[2])<=tol)
                for stratum,sub in [('all',mask),('wrong_sign_good_endpoint',mask&wrong_good)]:
                    scores=np.array([c[sub].mean() for c in curves])
                    loss=next((j for j in range(ref+1,grid.K) if np.all(scores[j:]<=scores[ref]-.05)),None)
                    deadlines.append(dict(d=d,b=b,tol=tol,pop=label,arm=arm,stratum=stratum,n=sub.sum(),
                                          reference=ref,loss=loss))
    save('curves.csv',allrows)
    save('strata.csv',allstrata)
    save('contrasts.csv',summary)
    save('deadlines.csv',deadlines)


if __name__ == '__main__':
    main()
