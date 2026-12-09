import csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.integrate import trapezoid
from numpy.polynomial.hermite import hermgauss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from law import Law
from kernel import Predictor, model
from timing_predictors import jacobian
from run_sweep import M2_LIST, KS, RADII, prefix_maps, Z
HERE=Path(__file__).resolve().parent
SAMPLES=np.array([0,.1,.25,.5,.75,.9,.99])
GH_N=150
GHZ,GHW=hermgauss(GH_N)
GHZ=GHZ*np.sqrt(2);GHW=GHW/np.sqrt(np.pi)

def sign_resolution(law,a):
    u,v=law.params(a)
    y=u+np.sqrt(v)*GHZ
    P=np.array([law.sign_probability(float(yi),a) for yi in y])
    return np.sum(GHW*(2*P-1)**2)

def report():
    summary=[]; quantiles=[]; formation=[]
    for K in KS:
     for m2 in M2_LIST:
      law=Law(m2,1-m2)
      pred=Predictor(law,model(law,K))
      prefix=prefix_maps(law,pred)
      # Exact physical / noise minimum costs, half-normal marginal over initial magnitude
      f=2*np.exp(-Z**2/2)/np.sqrt(2*np.pi)
      mean_phys = trapezoid(prefix*f, Z,axis=1)
      mean_noise = trapezoid((prefix/pred.scale[:,None])*f,Z,axis=1)
      adaptive_phys=trapezoid(prefix.min(axis=0)*f,Z)
      adaptive_noise=trapezoid((prefix/pred.scale[:,None]).min(axis=0)*f,Z)
      r_sign=np.array([sign_resolution(law,a) for a in pred.a])
      first50=np.where(r_sign>=.5)[0]
      mid=int(first50[0]) if len(first50) else None
      k_phys=int(mean_phys.argmin())
      k_noise=int(mean_noise.argmin())
      k_bimodal=next((int(k) for k,a in enumerate(pred.a) if a*m2/(1-a*m2)>1),None)
      summary.append(dict(K=K,m2=m2,tau2=1-m2,phys_fixed_mean=float(mean_phys.min()),phys_fixed_k=k_phys,phys_adapt_mean=float(adaptive_phys),phys_saving_pct=float(100*(mean_phys.min()-adaptive_phys)/mean_phys.min()),noise_fixed_mean=float(mean_noise.min()),noise_fixed_k=k_noise,noise_adapt_mean=float(adaptive_noise),noise_saving_pct=float(100*(mean_noise.min()-adaptive_noise)/mean_noise.min()),sign_resolution_k50=mid,bimodal_first_k=k_bimodal))
      for k,a in enumerate(pred.a):
       formation.append(dict(K=K,m2=m2,tau2=1-m2,k=k,alpha=float(a),sign_R=float(r_sign[k]),mixture_bimodal=bool(a*m2/(1-a*m2)>1)))
      for q in SAMPLES[1:]:
       qz=ndtri((1+q)/2)
       req = np.array([np.interp(qz,Z,prefix[k]) for k in range(K)])
       nq=req/pred.scale
       quantiles.append(dict(K=K,m2=m2,tau2=1-m2,q=q,phys_opt_k=int(req.argmin()),phys_req=float(req.min()),noise_opt_k=int(nq.argmin()),noise_req=float(nq.min())))
      print('K',K,'m2',m2,'sign midpoint',mid,'bimodal',k_bimodal,'phys saving',100*(mean_phys.min()-adaptive_phys)/mean_phys.min(), flush=True)
    def save(name,rows):
     with (HERE/name).open('w',newline='') as f:
      w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    save('adaptive_standardized.csv',summary);save('quantile_standardized.csv',quantiles);save('formation_standardized.csv',formation)
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for row,K in enumerate(KS):
      s=[r for r in summary if r['K']==K]
      sm=[r for r in __import__('csv').DictReader(open(HERE/'summary.csv')) if int(r['K'])==K and r['units']=='physical' and float(r['radius'])==.02]
      ax=axes[row,0]
      ax.plot([r['m2'] for r in s],[r['sign_resolution_k50'] for r in s],marker='s',label='Sign resolution first ≥50%')
      ax.plot([r['m2'] for r in sm],[int(r['k_ddim']) for r in sm],marker='o',label='Best steering k (physical 0.02)')
      ax.set_title(f'K={K}: formation and steering')
      ax.set_ylabel('Reverse sampling step k');ax.legend(fontsize=8);ax.grid(alpha=.25)
      ax=axes[row,1]
      ax.plot([r['m2'] for r in s],[r['phys_saving_pct'] for r in s],marker='o',label='Physical cost')
      ax.plot([r['m2'] for r in s],[r['noise_saving_pct'] for r in s],marker='o',label='Noise cost')
      ax.set_title(f'K={K}: adaptive minimum-control saving')
      ax.set_ylabel('Oracle cost reduction (%)');ax.legend(fontsize=8);ax.grid(alpha=.25)
      for ax in axes[row]:ax.set_xlabel('$m^2$ ($\\tau^2=1-m^2$)')
    fig.suptitle('Decision resolution and adaptive-control checks',fontsize=14)
    fig.tight_layout();fig.savefig(HERE/'formation_adaptive.png',dpi=180);plt.close(fig)

if __name__=='__main__': report()
