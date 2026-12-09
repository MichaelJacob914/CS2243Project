"""Paired empirical finite-DDIM rescue check for the standardized Gaussian-mixture sweep.

Standalone: reads ../data/standardized_curves.csv, standardized_summary.csv and
standardized_levels.csv from this Overleaf project. Numerical prefix updates use
exact posterior means and the saved schedule; they do NOT use analytically
inverted thresholds to classify simulated rescues.

Reproduces 5 independent sets of 131072 iid N(0,1) initial-noise samples,
paired across all k and settings; see README_OVERLEAF.md for source DDIM check.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent.parent
DATA=HERE/'data'
FIG=HERE/'figures'
N=131072
SEEDS=[103,509,1223,2027,7919]
M2_LIST=[0,.01,.025,.05,.1,.2,.3,.35,.4,.45,.5,.6,.45/.7,.7,.8,.9,.95,.98,.99]
CASES=[('physical',.02),('physical',.1),('noise',.1)]


def prefixes(z,alpha,m2):
    """The exact-score, *finite* deterministic DDIM prefix states (no clipping)."""
    x=z.copy()
    xs=[]
    for k,a in enumerate(alpha):
        xs.append(x)
        b=alpha[k+1] if k+1<len(alpha) else 1.0
        tau2=1-m2
        v=1-a+a*tau2
        u=np.sqrt(a*m2)
        clean=(np.sqrt(a)*tau2*x+(1-a)*np.sqrt(m2)*np.tanh(u*x/v))/v
        eps=(x-np.sqrt(a)*clean)/np.sqrt(1-a)
        x=np.sqrt(b)*clean+np.sqrt(1-b)*eps
    return xs


def run():
    truth=pd.read_csv(DATA/'standardized_summary.csv')
    curves=pd.read_csv(DATA/'standardized_curves.csv')
    levels=pd.read_csv(DATA/'standardized_levels.csv')
    rngs=[np.random.default_rng(seed) for seed in SEEDS]
    z_samples=[g.standard_normal(N) for g in rngs]
    detail=[]
    for K in (20,8):
        alpha=levels[(levels.K==K)&(levels.m2==0)].sort_values('k').alpha.to_numpy(dtype=float)
        # Each draw within a seed is shared by all levels, controls, and mixtures.
        for m2 in M2_LIST:
            for seed,z in zip(SEEDS,z_samples):
                xs=prefixes(z,alpha,m2)
                for units,radius in CASES:
                    gains=[]
                    for k,x in enumerate(xs):
                        h=radius if units=='physical' else radius*(1 if k==0 else np.sqrt(1-alpha[k]))
                        # The output sign agrees with prefix sign by the odd monotone DDIM suffix.
                        count=np.count_nonzero((x<0)&(x+h>0))
                        gains.append(count/N)
                        detail.append(dict(K=K,m2=m2,tau2=1-m2,units=units,radius=radius,seed=seed,n=N,k=k,empirical_gain=count/N,successes=count))
    detail_df=pd.DataFrame(detail)
    detail_df.to_csv(DATA/'standardized_empirical_by_seed.csv',index=False)
    pooled=detail_df.groupby(['K','m2','tau2','units','radius','k'],as_index=False).agg(empirical_gain=('empirical_gain','mean'),seed_sd=('empirical_gain','std'),successes=('successes','sum'),n=('n','sum'))
    # Numerical gold standard: independent finite-DDIM monotone-prefix inversion.
    compared=pooled.merge(curves[['K','m2','units','radius','k','alpha','t','ddim_gain','forward_gain']],on=['K','m2','units','radius','k'],how='left',validate='one_to_one')
    assert compared.ddim_gain.notna().all()
    compared['empirical_minus_exact_pp']=100*(compared.empirical_gain-compared.ddim_gain)
    compared['empirical_se_pp']=100*np.sqrt(compared.empirical_gain*(1-compared.empirical_gain)/compared.n)
    compared.to_csv(DATA/'standardized_empirical_curves.csv',index=False)
    rows=[]
    for (K,m2,units,radius),g in compared.groupby(['K','m2','units','radius']):
        g=g.sort_values('k')
        kg=int(g.iloc[g.empirical_gain.argmax()].k)
        ke=int(g.iloc[g.ddim_gain.argmax()].k)
        ref=truth[(truth.K==K)&np.isclose(truth.m2,m2)&(truth.units==units)&np.isclose(truth.radius,radius)].iloc[0]
        er=g[g.k==kg].iloc[0]
        ex=g[g.k==ke].iloc[0]
        rows.append(dict(K=K,m2=m2,tau2=1-m2,units=units,radius=radius,
                forward_opt_a=ref.continuous_forward_opt_a,
                forward_grid_k=int(ref.k_forward_grid),
                ddim_opt_k=ke,ddim_opt_t=int(ref.t_ddim),ddim_opt_alpha=float(ref.a_ddim),
                empirical_opt_k=kg,empirical_opt_t=int(er.t),empirical_opt_alpha=float(er.alpha),
                forward_opt_gain_pp=100*ref.continuous_forward_gain,
                ddim_opt_gain_pp=100*ex.ddim_gain,
                empirical_gain_at_emp_k_pp=100*er.empirical_gain,
                empirical_gain_at_exact_k_pp=100*ex.empirical_gain,
                empirical_opt_regret_exact_pp=100*(ex.ddim_gain-er.ddim_gain),
                empirical_opt_vs_step0_pp=100*(er.empirical_gain-float(g[g.k==0].empirical_gain.iloc[0])),
                empirical_exact_step_vs_step0_pp=100*(ex.empirical_gain-float(g[g.k==0].empirical_gain.iloc[0])),
                exact_opt_vs_step0_pp=100*(ex.ddim_gain-float(g[g.k==0].ddim_gain.iloc[0]))))
    ss=pd.DataFrame(rows).sort_values(['K','units','radius','m2'],ascending=[False,True,True,True])
    ss.to_csv(DATA/'standardized_empirical_comparisons.csv',index=False)
    assert len(ss)==19*2*len(CASES),len(ss)
    assert abs(compared.empirical_minus_exact_pp).max()<.12,compared.empirical_minus_exact_pp.abs().max()
    print('Cases:',len(ss),'per-step comparisons:',len(compared),'max observed sample-exact gap (pp):',round(compared.empirical_minus_exact_pp.abs().max(),5))
    print('Exact step agreement:',np.mean(ss.ddim_opt_k==ss.empirical_opt_k))
    print('Worst exact regret from MC selected step (pp):',ss.empirical_opt_regret_exact_pp.max())
    for m2 in [0,.2,.3,.4,.6,.8,.95]:
        r=ss[(ss.K==20)&np.isclose(ss.m2,m2)&(ss.units=='physical')&np.isclose(ss.radius,.02)].iloc[0]
        print(f'm2={m2:.2f}, forward a={r.forward_opt_a:.3f}, ddim k={r.ddim_opt_k}, MC k={r.empirical_opt_k}, regret={r.empirical_opt_regret_exact_pp:.6f} pp')
    plot(ss,compared)


def plot(ss,curve):
    plt.rcParams.update({'font.size':9})
    fig,ax=plt.subplots(2,2,figsize=(11.2,7.4),sharex=True)
    for j,rad in enumerate((.02,.1)):
        g=ss[(ss.K==20)&(ss.units=='physical')&np.isclose(ss.radius,rad)].sort_values('m2')
        a=ax[0,j]
        a.plot(g.m2,g.ddim_opt_k,'o-',label='Exact finite-DDIM optimum',lw=1.5)
        a.scatter(g.m2,g.empirical_opt_k,marker='x',s=45,label='Paired MC-selected step',zorder=3)
        a.plot(g.m2,g.forward_grid_k,'--',label='Exact forward-law rule on grid',lw=1)
        a.set_ylim(-1,20);a.set_ylabel('Selected reverse step k')
        a.set_title(f'Fixed physical displacement h={rad:g} | K=20')
        a.grid(alpha=.25)
        b=ax[1,j]
        b.plot(g.m2,g.empirical_opt_regret_exact_pp,'o-',label='MC-selected regret (exact rewards)')
        b.set_ylabel('True regret of MC-selected step (pp)')
        b.set_xlabel(r'$m^2$, with $\tau^2=1-m^2$')
        b.grid(alpha=.25)
    ax[0,0].legend(fontsize=7,loc='center left')
    fig.suptitle('Forward-law analytical vs finite-DDIM exact vs empirical timing',fontsize=13)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(FIG/'standardized_optima_comparison.png',dpi=180);plt.close(fig)
    show=[0,.3,.4,.8]
    fig,axs=plt.subplots(2,2,figsize=(10.9,7.3),sharex=True)
    for a,m2 in zip(axs.flat,show):
        g=curve[(curve.K==20)&np.isclose(curve.m2,m2)&(curve.units=='physical')&np.isclose(curve.radius,.02)].sort_values('k')
        a.plot(g.k,100*g.forward_gain,label='Exact forward marginal',lw=1.3)
        a.plot(g.k,100*g.ddim_gain,label='Exact finite DDIM',lw=1.5)
        a.errorbar(g.k,100*g.empirical_gain,yerr=1.96*g.empirical_se_pp,fmt='.',markersize=3,capsize=0,alpha=.58,label='Empirical MC (95% pointwise CI)')
        a.set_title(rf'$m^2={m2:g},\ \tau^2={1-m2:g}$');a.set_ylabel('Unconditional rescue gain (pp)')
        a.set_xlabel('Reverse step k');a.grid(alpha=.25)
        if m2==0:a.legend(fontsize=8)
    fig.suptitle('Same physical kick h=0.02: forward law, finite DDIM, and sampled trajectories',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.96]);fig.savefig(FIG/'standardized_threeway_gain.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.25))
    for j,K in enumerate((20,8)):
        a=axs[j]
        g=ss[(ss.K==K)&(ss.units=='physical')&np.isclose(ss.radius,.02)].sort_values('m2')
        a.plot(g.m2,g.exact_opt_vs_step0_pp,'o-',label='Exact finite DDIM improvement over k=0')
        se=100*np.sqrt((g.empirical_exact_step_vs_step0_pp/100).clip(lower=0)*(1-(g.empirical_exact_step_vs_step0_pp/100).clip(lower=0))/(N*len(SEEDS)))
        a.errorbar(g.m2,g.empirical_exact_step_vs_step0_pp,yerr=1.96*se,fmt='x--',capsize=2,label='Paired MC at exact oracle k (95% CI)')
        a.set_xlabel(r'$m^2$ ($m^2+\tau^2=1$)');a.set_ylabel('Best timing gain over first step (pp)')
        a.set_title(f'K={K}');a.grid(alpha=.25)
        a.legend(fontsize=7)
    fig.suptitle('Small but positive finite-DDIM timing gains need paired uncertainty',fontsize=12)
    fig.tight_layout(rect=[0,0,1,.95]);fig.savefig(FIG/'standardized_empirical_advantage.png',dpi=180);plt.close(fig)

if __name__=='__main__':run()
