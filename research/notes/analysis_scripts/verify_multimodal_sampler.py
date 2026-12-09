"""Cross-check generalized exact-score NumPy DDIM against CS2243 adsrl.sampler."""
from pathlib import Path
from types import SimpleNamespace
import sys
import os
import numpy as np
import torch
from multimodal_exact_score_sweep import make_centers,sample_sobol,schedule,update

PROJECT = Path(__file__).resolve().parents[1]
candidates = [
    Path(os.environ['CS2243_REPO']) if 'CS2243_REPO' in os.environ else None,
    PROJECT.parent / 'CS2243Project',
    PROJECT.parent / 'inspection' / 'CS2243Project',
    Path.cwd(),
]
REPO = next((p for p in candidates if p is not None and (p/'adsrl'/'sampler.py').exists()), None)
if REPO is None:
    raise SystemExit('CS2243 sampler source not found: set CS2243_REPO=/path/to/CS2243Project')
sys.path.insert(0,str(REPO))
from adsrl.sampler import ddim_step, steered_ddim_sample

def make_mod(C,rho):
    a,_=schedule(20)
    alpha=torch.tensor(a,dtype=torch.float64)
    sqrt_term=torch.sqrt(1-alpha)
    C=torch.tensor(C,dtype=torch.float64)
    def epsilon(y,t,cond=None):
        al=alpha[0] if isinstance(t,int) else torch.tensor(a,dtype=y.dtype)[((95-t)//5).long()].reshape(-1,1,1)
        # if t=95 returns alpha0, etc.
        v=1-al*rho
        logits=(al.sqrt()/v)*(y@C.T)
        weights=torch.softmax(logits,dim=-1)
        c_post=weights@C
        x0=al.sqrt()*(1-rho)/v*y+(1-al)/v*c_post
        return (y-al.sqrt()*x0)/(1-al).sqrt()
    return SimpleNamespace(network=epsilon,actor=epsilon,use_ddim=True,
        ddim_t=torch.arange(19,-1,-1,dtype=torch.long)*5,
        ddim_alphas=alpha,
        ddim_alphas_prev=torch.cat((alpha[1:],torch.ones(1,dtype=torch.float64))),
        ddim_sqrt_one_minus_alphas=sqrt_term,
        denoised_clip_value=None,eps_clip_value=None,final_action_clip_value=None)

for M,rho in [(2,.6),(4,.6),(8,.1875),(16,.6)]:
    C=make_centers(M,rho); d=M-1
    mod=make_mod(C,rho)
    z=sample_sobol(256,d,837); h=.5; u=C[0]/np.linalg.norm(C[0]); alpha,_=schedule(20)
    for k in [0,3,10,19]:
        # NumPy simulate exact input kick and remaining suffix; sampled initial noises paired.
        y=z.copy()
        for j in range(k):y=update(y,alpha[j],alpha[j+1],C,rho)
        y+=h*u
        for j in range(k,20):y=update(y,alpha[j],alpha[j+1] if j+1<20 else 1.,C,rho)
        c=h/(1 if k==0 else np.sqrt(1-alpha[k]))
        w=np.broadcast_to(c*u, z.shape)
        out=steered_ddim_sample(mod,{},torch.tensor(z,dtype=torch.float64).unsqueeze(1),k,
             torch.tensor(w.copy(),dtype=torch.float64).unsqueeze(1),kick=True).squeeze(1).numpy()
        err=np.max(np.abs(y-out))
        target_np=np.argmax(y@C.T,axis=1)
        target_pt=np.argmax(out@C.T,axis=1)
        mismatch=np.count_nonzero(target_np!=target_pt)
        assert mismatch==0, (M,k,mismatch)
        assert err<2e-10, (M,k,err)
        print(f'M={M:2d}, d={d:2d}, k={k:2d} max_abs={err:.2g} target mismatches={mismatch}')
print('All direct repository DDIM comparisons passed.')
