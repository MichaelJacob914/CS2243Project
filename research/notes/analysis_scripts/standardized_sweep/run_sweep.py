"""Standardized two-route mixture sweep against the existing CS2243 toy's unclipped DDIM kernel.

Usage from CS2243Project root:
 PYTHONPATH=.:scripts/exp14:research/toy_experiments/mixture/src python path/to/run_sweep.py
Or from review snapshot: set PYTHONPATH to paths containing adsrl, scripts/exp14, mixture/src.
"""
import os, sys, csv
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize_scalar
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    from kernel import model, Predictor
    from law import Law
    from timing_predictors import jacobian
except ImportError as e:
    raise SystemExit('Set PYTHONPATH to your repo root, scripts/exp14, and toy_experiments/mixture/src') from e

HERE=Path(__file__).resolve().parent
M2_LIST=sorted(set([0,.01,.025,.05,.1,.2,.3,.35,.4,.45,.5,.6, .45/.7, .7,.8,.9,.95,.98,.99]))
KS=[20,8]
RADII=[.02,.1,.3,1.0]
Z=np.r_[0.,np.geomspace(1e-9,.05,5000),np.linspace(.05001,8,13000)]
FWD_GRID=np.linspace(0,1,2001)


def prefix_maps(law, pred):
    """T_k(z) computed using exact epsilon/DDIM map, sampled for monotone inverse interpolation."""
    K=len(pred.a)
    out=np.empty((K,len(Z)),dtype=np.float64)
    x=Z.copy()
    for k,(a,b) in enumerate(zip(pred.a,pred.b)):
        out[k]=x
        clean=law.clean(x,a)
        eps=(x-np.sqrt(a)*clean)/np.sqrt(1-a)
        x=np.sqrt(b)*clean + np.sqrt(1-b)*eps
    if np.any(np.diff(out,axis=1)<=0):
        raise ValueError('Non-monotonic prefix map found')
    return out


def fwd_best(law, units, radius):
    a=FWD_GRID
    h=radius if units=='physical' else radius*np.sqrt(1-a)
    # Endpoints 0/1 are forward reference only; at a=1 fixed-noise kick vanishes.
    gains=law.gain(a,h)
    j=int(np.argmax(gains))
    return a[j],float(gains[j]),float(gains[0]),float(gains[-1])


def main():
    import torch
    torch.set_num_threads(1)
    cases=[]; levels=[]
    for K in KS:
        for m2 in M2_LIST:
            law=Law(m2,1-m2)
            pred=Predictor(law,model(law,K))
            pref=prefix_maps(law,pred)
            J=jacobian(pred)
            assert np.allclose(J, (pref[:,1]-pref[:,0])/(Z[1]-Z[0]),rtol=1e-5,atol=1e-6)
            assert np.isclose(pred.a[0],.003881,rtol=1e-3) if K==20 else True
            boundary_density=1/np.sqrt(2*np.pi)*1/J
            for k in range(K):
                levels.append(dict(K=K,m2=m2,tau2=1-m2,k=k,t=int(pred.mod.ddim_t[k]),alpha=pred.a[k],logsnr=np.log(pred.a[k]/(1-pred.a[k])),prefix_density=float(boundary_density[k]),jacobian=float(J[k]),scale=float(pred.scale[k]),forward_density=float(law.pdf(0,pred.a[k])),forward_sign_R=float(law.features(pred.a[k])['sign_R']) if k in (0,K//2,K-1) else np.nan))
            for units in ('physical','noise'):
                for radius in RADII:
                    h=radius*np.ones(K) if units=='physical' else radius*pred.scale
                    gain=np.array([ndtr(np.interp(hk,pref[k],Z))-.5 for k,hk in enumerate(h)])
                    fwd=law.gain(pred.a,h)
                    kbest=int(gain.argmax()); kfwd=int(fwd.argmax()); klocal=int((h/J).argmax())
                    acont,gcont,g0,g1=fwd_best(law,units,radius)
                    feasible=(h/pred.scale<=1+1e-12)
                    kcap=int(np.where(feasible, gain,-np.inf).argmax())
                    case=dict(K=K,m2=m2,tau2=1-m2,units=units,radius=radius,
                              k_ddim=kbest,t_ddim=int(pred.mod.ddim_t[kbest]),a_ddim=float(pred.a[kbest]),
                              gain_ddim=float(gain[kbest]),gain_step0=float(gain[0]),gain_last=float(gain[-1]),
                              dd_vs_early_pp=float(100*(gain[kbest]-gain[0])),
                              dd_vs_last_pp=float(100*(gain[kbest]-gain[-1])),
                              dd_vs_second_pp=float(100*np.sort(gain)[-1]-100*np.sort(gain)[-2]),
                              k_forward_grid=kfwd,forward_grid_opt_a=float(pred.a[kfwd]),
                              forward_grid_gain=float(fwd[kfwd]),continuous_forward_opt_a=float(acont),
                              continuous_forward_gain=float(gcont),
                              continuous_vs_noisy_pp=float(100*(gcont-g0)),
                              k_local=klocal,local_regret_pp=float(100*(gain[kbest]-gain[klocal])),
                              k_cap=kcap,cap_best_gain=float(gain[kcap]),cap_loss_pp=float(100*(gain[kbest]-gain[kcap])))
                    cases.append(case)
                    for k in range(K):
                        key=(K,m2,units,radius,k)
                        # curves saved separately for plots
                        allcurves.append(dict(K=K,m2=m2,tau2=1-m2,units=units,radius=radius,k=k,t=int(pred.mod.ddim_t[k]),alpha=float(pred.a[k]),ddim_gain=float(gain[k]),forward_gain=float(fwd[k]),h=float(h[k]),feasible=bool(feasible[k])))
            print(f'K={K:2} m2={m2:.3f}  jac(k*)={J.argmin():2d} physical h=.02 k*={next(x["k_ddim"] for x in cases[::-1] if x["K"]==K and x["m2"]==m2 and x["units"]=="physical" and x["radius"]==.02)}',flush=True)
    def write(n,rs):
        with (HERE/n).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rs[0])); w.writeheader();w.writerows(rs)
    write('summary.csv',cases);write('curves.csv',allcurves);write('levels.csv',levels)
    make_plots(cases,allcurves,levels)
    print('Wrote',HERE,flush=True)


def make_plots(cases,curves,levels):
    # 1. Optimum vs mixture strength for different steering radii, two samplers.
    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for row,K in enumerate(KS):
        for col,units in enumerate(('physical','noise')):
            ax=axes[row,col]
            for rad in RADII:
                s=sorted([r for r in cases if r['K']==K and r['units']==units and r['radius']==rad],key=lambda x:x['m2'])
                ax.plot([r['m2'] for r in s],[r['k_ddim'] for r in s],marker='o',markersize=3,label=f'{rad:g}')
            ax.set_title(f'K={K} | fixed {units} radius')
            ax.set_ylabel('Best DDIM step k')
            ax.set_ylim(-.8,K-.2);ax.grid(alpha=.25)
            ax.set_xlabel('$m^2$ (with $\\tau^2=1-m^2$)')
            ax.legend(title='radius',fontsize=8)
    fig.suptitle('Standardized Gaussian mixtures: optimal steering step',fontsize=14)
    fig.tight_layout();fig.savefig(HERE/'optimal_steps.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(2,2,figsize=(12,8),sharex=True)
    for row,K in enumerate(KS):
        for col,units in enumerate(('physical','noise')):
            ax=axes[row,col]
            for rad in RADII:
                s=sorted([r for r in cases if r['K']==K and r['units']==units and r['radius']==rad],key=lambda x:x['m2'])
                ax.plot([r['m2'] for r in s],[r['dd_vs_early_pp'] for r in s],marker='o',markersize=3,label=f'{rad:g}')
            ax.set_title(f'K={K} | fixed {units} radius')
            ax.set_ylabel('Best gain minus k=0 (pp)')
            ax.grid(alpha=.25);ax.set_xlabel('$m^2$')
            ax.legend(title='radius',fontsize=8)
    fig.suptitle('How much does optimizing the timestep actually help?',fontsize=14)
    fig.tight_layout();fig.savefig(HERE/'advantage_over_early.png',dpi=180);plt.close(fig)

    show_m2=[0,.2,.4,.6,.8,.95]
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for col,rad in enumerate((.02,.1)):
        for row,units in enumerate(('physical','noise')):
            ax=axes[row,col]
            for m2 in show_m2:
                s=sorted([r for r in curves if r['K']==20 and r['m2']==m2 and r['units']==units and r['radius']==rad],key=lambda x:x['k'])
                ax.plot([r['k'] for r in s],[100*r['ddim_gain'] for r in s],label=f'$m^2={m2:g}$')
            ax.set_title(f'20-step DDIM | {units} radius {rad}')
            ax.set_xlabel('Denoising step k');ax.set_ylabel('Unconditional gain (pp)')
            ax.grid(alpha=.25);ax.legend(fontsize=8)
    fig.suptitle('Steering-success curves across standardized mixture separations',fontsize=14)
    fig.tight_layout();fig.savefig(HERE/'steering_curves.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.6))
    for ax, K in zip(axes, KS):
        for m2 in show_m2:
            s=sorted([r for r in levels if r['K']==K and r['m2']==m2],key=lambda x:x['k'])
            ax.plot([r['k'] for r in s],[r['prefix_density'] for r in s],label=f'$m^2={m2:g}$')
        ax.set_title(f'{K}-step finite DDIM')
        ax.set_xlabel('Denoising step k');ax.set_ylabel('DDIM prefix density at decision boundary')
        ax.legend(fontsize=8);ax.grid(alpha=.25)
    fig.suptitle('Finite-DDIM boundary density need not follow standardized forward marginals',fontsize=13)
    fig.tight_layout();fig.savefig(HERE/'boundary_density.png',dpi=180);plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for ax,K in zip(axes,KS):
        for rad in RADII:
            s=sorted([r for r in cases if r['K']==K and r['units']=='physical' and r['radius']==rad],key=lambda x:x['m2'])
            ax.plot([r['m2'] for r in s],[r['local_regret_pp'] for r in s],marker='o',markersize=3,label=f'{rad:g}')
        ax.set_title(f'K={K} | physical')
        ax.set_xlabel('$m^2$');ax.set_ylabel('Local Jacobian regret (pp)')
        ax.grid(alpha=.25);ax.legend(title='radius',fontsize=8)
    fig.suptitle('When does the local predictor break at finite control?',fontsize=14)
    fig.tight_layout();fig.savefig(HERE/'local_predictor_regret.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    allcurves=[]
    main()
