"""Verify clipped feasible interval endpoints against the repository, including saturation."""
import sys
import numpy as np
import torch
from oracle import HERE, p, save
sys.path.insert(0,str(HERE.parent/"experiment_a"))
import run as a


def main():
    torch.set_num_threads(1)
    grid=p.Grid(20)
    grid.model.denoised_clip_value=1.
    grid.model.eps_clip_value=2.
    grid.model.final_action_clip_value=1.
    z=np.random.default_rng(2243112).normal(size=(4096,2))
    zz=torch.from_numpy(z[:,None,:])
    eb=a.bank(grid.a,0.,z[:,1],True,False)
    rb=a.bank(grid.a,.75,z[:,0],True,False)
    rows=[]
    for k,((ur,cr,t),(ue,ce,_)) in enumerate(zip(rb,eb)):
        h=np.sqrt(1-grid.a[k]) if k else 1.
        outputs=[]
        for sign in (-1,1):
            direction=np.ones_like(z)
            direction[:,1]=sign
            y=np.column_stack((cr+h,ce+h*sign))
            out=p.steered_ddim_sample(grid.model,{},zz,k,torch.from_numpy(direction[:,None,:]))[:,0].numpy()
            clean=np.column_stack((a.suffix(y[:,0],grid.a,k,.75,True),a.suffix(y[:,1],grid.a,k,0.,True)))
            err=np.max(abs(clean-out))
            assert err<1e-10 and np.array_equal(out[:,0]>p.R_MIN,y[:,0]>t)
            outputs.append((.25*out[:,1],.25*clean[:,1],err))
        for g in p.TARGETS:
            def attainable(i):
                return (outputs[0][i]<=g+p.TOL+1e-14)&(outputs[1][i]>=g-p.TOL-1e-14)
            diff=np.count_nonzero(attainable(0)!=attainable(1))
            assert not diff
            rows.append(dict(k=k,mag=g,n=len(z),endpoint_mismatches=diff,
                             max_coefficient_error=max(q[2] for q in outputs),
                             upper_clean_saturation=np.mean(outputs[1][0]==.25),
                             lower_clean_saturation=np.mean(outputs[0][0]==-.25)))
    save("clipped_checks.csv",rows)


if __name__=="__main__":
    main()
