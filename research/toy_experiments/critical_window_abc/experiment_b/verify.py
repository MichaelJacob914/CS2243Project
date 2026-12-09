"""Execute randomized paired witnesses via the unchanged repository DDIM sampler."""
import numpy as np
import torch
from oracle import p, save, N


def main():
    torch.set_num_threads(1)
    grid=p.Grid(20)
    rng=np.random.default_rng(2243110)
    rows=[]
    for side in (-1,1):
        for goal in (-.30,-.10,.10,.30):
            z=rng.normal(size=(N,2))
            r,e=z.T
            for k,a in enumerate(grid.a):
                s=np.sqrt(1-a) if k else 1.
                cr=grid.center(r,k,True)
                ce=np.sqrt(a*grid.a[k-1])*grid.prefix_e[k-1]*e if k else np.zeros_like(e)
                base=np.column_stack((grid.center(r,k,False),grid.prefix_e[k]*e))
                center=np.column_stack((cr,ce))
                J=grid.suffix_e[k]
                for arm,origin,h in [('native',center,s),('kick',base,s),('physical25',base,.25),('physical50',base,.50)]:
                    low=np.maximum(origin[:,1]-h,(goal-p.TOL)/(.25*J))
                    high=np.minimum(origin[:,1]+h,(goal+p.TOL)/(.25*J))
                    ye=np.clip((low+high)/2,origin[:,1]-h,origin[:,1]+h)
                    y=np.column_stack((origin[:,0]+side*h,ye))
                    zz=torch.from_numpy(z[:,None,:])
                    w=torch.from_numpy(((y-center)/s)[:,None,:])
                    out=p.steered_ddim_sample(grid.model,{},zz,k,w)[:,0,:].numpy()
                    route,endpoint=p.predicates(p.trajectory(out),side,goal)
                    t=p.inverse(lambda x:grid.route(x,k,grid.K),p.R_MIN)
                    errors=np.sum(route!=(side*origin[:,0]+h>t))+np.sum(endpoint!=(low<=high))
                    deviation=np.max(abs(out-np.column_stack((grid.route(y[:,0],k,grid.K),J*y[:,1]))))
                    assert errors==0 and deviation<1e-10
                    rows.append(dict(side=side,goal=goal,k=k,arm=arm,paths=N,errors=errors,max_error=deviation))
    save('execution_checks.csv',rows)


if __name__=='__main__':
    main()
