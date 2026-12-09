"""Resolution sweep with the SAME first/last training times (95..0), unlike default K=8."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from law import Law
from kernel import Predictor,model
from run_sweep import Z,prefix_maps
HERE=Path(__file__).resolve().parent
M2=[0.,.3,.4,.8]
KS=[8,12,20,32,48,96]
rows=[]
for m2 in M2:
 for K in KS:
  law=Law(m2,1-m2)
  mod=model(law,K)
  t=np.rint(np.linspace(95,0,K)).astype(int)
  assert len(set(t))==K
  mod.ddim_t=torch.tensor(t,dtype=torch.long)
  a=mod.alphas_cumprod[mod.ddim_t]
  mod.ddim_alphas=a
  mod.ddim_alphas_prev=torch.cat((a[1:],a.new_ones(1)))
  mod.ddim_sqrt_one_minus_alphas=torch.sqrt(1-a)
  pred=Predictor(law,mod)
  prefixes=prefix_maps(law,pred)
  h=.02
  gains=np.array([ndtr(np.interp(h,prefixes[k],Z))-.5 for k in range(K)])
  best=int(gains.argmax())
  rows.append(dict(m2=m2,tau2=1-m2,K=K,t0=int(pred.mod.ddim_t[0]),k_best=best,t_best=int(pred.mod.ddim_t[best]),alpha_best=float(pred.a[best]),gain_best=float(gains[best]),gain0=float(gains[0]),advantage_pp=float(100*(gains[best]-gains[0]))))
with (HERE/'step_convergence_fixed_start.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(8,5))
for m2 in M2:
 s=[r for r in rows if r['m2']==m2]
 ax.plot([r['K'] for r in s],[r['advantage_pp'] for r in s],marker='o',label=f'$m^2={m2:g}$')
ax.set_xlabel('DDIM steps K (all start at training t=95)')
ax.set_ylabel('Best physical h=0.02 gain minus step 0 (pp)')
ax.set_title('Finite-DDIM timing advantage decreases with smaller step size')
ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(HERE/'step_convergence_fixed_start.png',dpi=180);plt.close(fig)
print('Saved',len(rows),'cases')
for m2 in M2:
 print(m2,[(r['K'],round(r['advantage_pp'],6),round(r['alpha_best'],4)) for r in rows if r['m2']==m2])
