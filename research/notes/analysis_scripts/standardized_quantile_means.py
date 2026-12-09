"""Exact 1D DDIM quantile-conditioned means under Cov(X)=1, with fixed radius comparators."""
from pathlib import Path
import math,csv
import numpy as np
from scipy.special import ndtri
from numpy.polynomial.legendre import leggauss
from multimodal_exact_score_sweep import make_centers,update,schedule,DATA,FIGS
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

rho_values=[.0,.2,.4,.6,.8,.95]
qs=sorted(set([round(float(q),4) for q in np.linspace(.01,.99,99)]+[1.]))
a,_=schedule(20)
legx,legw=leggauss(160)
results=[]
for rho in rho_values:
    centers=make_centers(2,rho) if rho>0 else np.array([[0.], [0.]])
    for q in qs:
        xmax=float(ndtri((1+q)/2)) if q<1 else 9.
        z=.5*xmax*(legx+1)
        weight=.5*xmax*legw*(np.exp(-z*z/2)/np.sqrt(2*np.pi))
        yy=z[:,None]
        means=[]
        for k in range(20):
            physical=(2/q)*np.dot(yy[:,0],weight)
            noise=physical/(1 if k==0 else math.sqrt(1-a[k]))
            means.append((physical,noise))
            b=a[k+1] if k<19 else 1.
            yy=update(yy,a[k],b,centers,rho)
        kb=int(np.argmin([x[0] for x in means]))
        kn=int(np.argmin([x[1] for x in means]))
        results.append(dict(m2=rho,tau2=1-rho,q=q,physical_mean_opt_k=kb,
                            physical_mean=means[kb][0],noise_mean_opt_k=kn,
                            noise_mean=means[kn][1]))
with (DATA/'standardized_quantile_means.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
# Check full 1D means against prior sweep at same rho.
ref={float(r['m2']):r for r in csv.DictReader((DATA/'standardized_adaptive_standardized.csv').open()) if int(r['K'])==20}
for rho in rho_values:
    got=next(r for r in results if r['m2']==rho and r['q']==1.)
    assert abs(got['physical_mean']-float(ref[rho]['phys_fixed_mean']))<1e-6,(rho,got,ref[rho])
    assert got['physical_mean_opt_k']==int(ref[rho]['phys_fixed_k'])
print('Validated full-distribution means against existing standardized 1D sweep.')
fig, ax=plt.subplots(figsize=(8,3.8))
for rho in [.2,.4,.6,.8,.95]:
    vals=[r for r in results if r['m2']==rho]
    ax.step([100*r['q'] for r in vals],[r['physical_mean_opt_k'] for r in vals],where='post',label=f'$m^2={rho}$',linewidth=1.9)
ax.set_xlabel('Easiest fraction of negative actions (%)')
ax.set_ylabel('Best physical-control step $k$\n(cumulative individualized mean)')
ax.set_ylim(-.5,19.5);ax.grid(alpha=.25)
ax.legend(ncol=3,fontsize=8)
fig.tight_layout()
fig.savefig(FIGS/'standardized_quantile_mean_optima.png',dpi=170)
for r in results:
 if r['m2'] in [.2,.4,.6,.8,.95] and r['q'] in [.1,.5,.9,1.]:print(r)
