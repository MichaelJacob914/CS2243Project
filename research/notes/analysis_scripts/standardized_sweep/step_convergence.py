"""Check finite-DDIM discretization dependence with multiple sampler resolutions."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from law import Law
from kernel import Predictor,model
from run_sweep import Z,prefix_maps
HERE=Path(__file__).resolve().parent
M2=[0.,.3,.4,.8]
KS=[8,10,20,25,50,100]
rows=[]
for m2 in M2:
 for K in KS:
  law=Law(m2,1-m2)
  pred=Predictor(law,model(law,K))
  prefixes=prefix_maps(law,pred)
  h=.02
  gains=np.array([ndtr(np.interp(h,prefixes[k],Z))-.5 for k in range(K)])
  best=int(gains.argmax())
  rows.append(dict(m2=m2,tau2=1-m2,K=K,t0=int(pred.mod.ddim_t[0]),k_best=best,alpha_best=float(pred.a[best]),gain_best=float(gains[best]),gain0=float(gains[0]),advantage_pp=float(100*(gains[best]-gains[0])),last_minus_early_pp=float(100*(gains[-1]-gains[0]))))
with (HERE/'step_convergence.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
fig,ax=plt.subplots(figsize=(8,5))
for m2 in M2:
 s=[r for r in rows if r['m2']==m2]
 ax.plot([r['K'] for r in s],[r['advantage_pp'] for r in s],marker='o',label=f'$m^2={m2:g}$')
ax.set_xlabel('Number of DDIM steps K')
ax.set_ylabel('Best physical h=0.02 gain minus step 0 (pp)')
ax.set_title('Standardized family: finite-sampler timing advantage shrinks with resolution')
ax.legend();ax.grid(alpha=.25)
fig.tight_layout();fig.savefig(HERE/'step_convergence.png',dpi=180);plt.close(fig)
print('Saved',len(rows),'cases')
