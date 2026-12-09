"""Independent repository execution, paired uncertainty and output RMS calibration."""
import run as a

import numpy as np
import torch
from scipy.optimize import brentq

N = a.N


def checks():
    seed = np.random.default_rng(a.SEED)
    states = seed.normal(size=(N,4))
    redraws = seed.uniform(-1,1,(N,32))
    z = states[:,:2].copy()
    K = 20
    alphas = a.levels(K,"cosine")
    thresholds = [r[2] for r in a.bank(alphas,.75,z[:,0],False,False)]
    rows,boot = [],[]
    tensor = torch.from_numpy(z[:,None])
    for clipped in (False,True):
        grid = a.pilot.Grid(K)
        if clipped:
            grid.model.denoised_clip_value=1.
            grid.model.eps_clip_value=2.
            grid.model.final_action_clip_value=1.
        route_bank = list(a.bank(alphas,.75,z[:,0],clipped,False))
        end_bank = list(a.bank(alphas,0.,z[:,1],clipped,False))
        metrics = []
        for k, (u,c,t) in enumerate(route_bank):
            s=np.sqrt(1-alphas[k]) if k else 1.
            r=z[:,0]
            side=-np.sign(r)
            base=np.column_stack((u,end_bank[k][0]))
            center=np.column_stack((c,end_bank[k][1]))
            clean=a.posterior(u,alphas[k],.75)
            eps=(u-np.sqrt(alphas[k])*np.clip(clean,-1,1))/np.sqrt(1-alphas[k])
            clean_hit=(abs(clean)>1).mean() if clipped else 0.
            eps_hit=(abs(eps)>2).mean() if clipped else 0.
            if not clipped:
                metrics.append(np.array([(abs(c)+t < s).astype(float),
                         (side[:,None]*(c[:,None]+s*redraws)>t).mean(1)]))
            for arm in ("native","kick","physical"):
                radius=.5 if arm=="physical" else s
                v=center if arm=="native" else base
                y=v.copy()
                y[:,0]+=side*radius
                w=torch.from_numpy(((y-center)/s)[:,None])
                output=a.pilot.steered_ddim_sample(grid.model,{},tensor,k,w)[:,0].numpy()
                pred=np.stack((a.suffix(y[:,0],alphas,k,.75,clipped),
                               a.suffix(y[:,1],alphas,k,0.,clipped)),axis=1)
                safe,_=a.pilot.predicates(a.pilot.trajectory(output),side,0.)
                errors=np.max(abs(output-pred))
                mismatches=np.count_nonzero(safe!=(side*y[:,0]>t))
                sign_mismatches=np.count_nonzero((side*output[:,0]>0)!=(side*y[:,0]>0))
                assert errors<1e-9 and not mismatches and not sign_mismatches
                rows.append(dict(clip=clipped,k=k,arm=arm,paths=N,coefficient_error=errors,
                                 sign_errors=sign_mismatches,safe_errors=mismatches,
                                 clean_clip_incidence=clean_hit,eps_clip_incidence=eps_hit))
        if not clipped:
            vals=np.array(metrics).reshape(2*K,N)
            means=vals.mean(1)
            # A bootstrap unit is a baseline path with all steps and all redraws.
            brng=np.random.default_rng(a.SEED+90)
            reps=[]
            for _ in range(20):
                counts=brng.multinomial(N,np.full(N,1/N),size=100)
                reps.extend(counts@vals.T/N)
            reps=np.array(reps)
            for idx,key in enumerate(("authority","random_safe")):
                band=np.quantile(np.max(abs(reps[:,idx::2]-means[idx::2]),axis=1),.95)
                for k in range(K):
                    val=means[2*k+idx]
                    boot.append(dict(metric=key,k=k,mean=val,sim95_lower=max(0,val-band),
                                     sim95_upper=min(1,val+band),bootstrap_paths=N,replicates=len(reps)))
    a.write("execution_checks.csv",rows)
    a.write("paired_bootstrap.csv",boot)


def calibration():
    # Coupled displacement, using identical pre-generated base and command directions.
    rng=np.random.default_rng(a.SEED+80)
    z=rng.normal(size=(N,2))
    direction=rng.uniform(-1,1,z.shape)
    levels=a.levels(20,"cosine")
    rb=list(a.bank(levels,.75,z[:,0],False,False))
    eb=list(a.bank(levels,0.,z[:,1],False,False))
    base=np.column_stack((a.suffix(z[:,0],levels,0,.75),a.suffix(z[:,1],levels,0,0.)))
    def rms(y,k):
        dr=a.suffix(y[:,0],levels,k,.75)-base[:,0]
        de=a.suffix(y[:,1],levels,k,0.)-base[:,1]
        return np.sqrt(np.mean((dr[:,None]*a.TENT+de[:,None]*a.LAND)**2))
    target=rms(direction,0)
    rows,summaries=[],[]
    for k,level in enumerate(levels):
        u=np.column_stack((rb[k][0],eb[k][0]))
        c=np.column_stack((rb[k][1],eb[k][1]))
        s=np.sqrt(1-level) if k else 1.
        for arm,center,scale,cap in (("native",c,s,1.),("kick",u,s,1.),("physical",u,1.,.5)):
            def displacement(gamma):
                return rms(center+gamma*scale*direction,k)
            scales=np.linspace(0,cap,41)
            values=np.array([displacement(gamma) for gamma in scales])
            for gamma,val in zip(scales,values):
                rows.append(dict(k=k,actuator=arm,gamma=gamma,rms=val,target=target,cap=cap))
            roots=[v for v,y in zip(scales,values) if abs(y-target)<1e-13]
            for lo,hi,yl,yh in zip(scales[:-1],scales[1:],values[:-1],values[1:]):
                if (yl-target)*(yh-target)<0:
                    roots.append(brentq(lambda x:displacement(x)-target,lo,hi))
            gamma=min(roots) if roots else np.nan
            # Recompute optimized safe reversal under each feasible calibrated cap.
            q=np.nan
            if roots:
                ranks=(np.arange(N)+.5)/N
                uq,cq,t=list(a.bank(levels,.75,a.ndtri((1+ranks)/2),False,False))[k]
                v=cq if arm=="native" else uq
                q=((t+v)<scale*gamma).mean()
            summaries.append(dict(k=k,actuator=arm,target=target,calibrated_gamma=gamma,
                                  attained=displacement(gamma) if roots else np.nan,
                                  min_grid=values.min(),max_grid=values.max(),
                                  nonmonotone=bool(np.any(np.diff(values)<-1e-10)),
                                  optimized_safe_Q=q))
    a.write("calibration_curves.csv",rows)
    a.write("calibrated_authority.csv",summaries)


if __name__=="__main__":
    torch.set_num_threads(1)
    a.OUT.mkdir(exist_ok=True)
    checks()
    calibration()
