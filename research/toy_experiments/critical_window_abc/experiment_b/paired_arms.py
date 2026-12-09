"""Paired arm contrasts on the same final paths, and disaggregated signed-task data."""
import numpy as np
from oracle import HERE, N, p, save


def main():
    grid=p.Grid(20)
    contrasts, cells=[],[]
    for tol in (.05,.035,.075):
        data=np.load(HERE/f"paired_{tol}.npz")
        z,side,goal=data["z"],data["side"],data["goal"]
        r,e=z.T
        base_landing=.25*grid.prefix_e[-1]*e
        base_end=abs(base_landing-goal)<=tol
        cutoff=p.R_MIN if tol==.05 else .4/(.8*(1-.375))
        base_route=side*grid.route(r,0,20)>cutoff
        target=np.unique(abs(goal))
        native=np.unpackbits(data["native"],axis=1).astype(bool)
        for name in data.files:
            if name in ("z","side","goal","perm"):
                continue
            hits=np.unpackbits(data[name],axis=1).astype(bool)
            shifted=base_landing+goal*(1-grid.prefix_e[-1]*np.sqrt(grid.a[0]))
            baseline=base_route & ((abs(shifted-goal)<=tol) if name=="goal_prior" else base_end)
            for k,x in enumerate(hits):
                for s,g in zip(side[::N],goal[::N]):
                    mask=(side==s)&(goal==g)
                    cells.append(dict(tol=tol,k=k,arm=name,side=int(s),goal=g,n=N,U=x[mask].mean(),
                                      gain_over_base=x[mask].mean()-baseline[mask].mean(),
                                      gain_over_initial=x[mask].mean()-hits[0,mask].mean()))
                if tol!=.05 or name in ("native","rms"):
                    continue
                diff=native[k].astype(float)-x
                for label in ("mix",*target):
                    mag=np.isin(abs(goal),(.1,.3)) if label=="mix" else abs(goal)==label
                    for sub,mask in (("all",mag),("wrong_sign_good_endpoint",mag&(r*side<0)&base_end),
                                     ("initially_bad_endpoint",mag&~base_end)):
                        delta=diff[mask].mean()
                        # Stratified ratio-estimator influence variance: fixed signed-task counts.
                        centered=np.where(mask,diff-delta,0.).reshape(-1,N)
                        se=np.sqrt(N*centered.var(1,ddof=1).sum())/mask.sum()
                        contrasts.append(dict(k=k,mag=label,stratum=sub,contrast="native_minus_"+name,
                                              n=mask.sum(),delta=delta,lower=delta-1.96*se,upper=delta+1.96*se))
    save("signed_cells.csv",cells)
    save("paired_arms.csv",contrasts)


if __name__=="__main__":
    main()
