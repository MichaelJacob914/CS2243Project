"""Exact q-quantile radius to switch final sign for the finite DDIM Gaussian mixture.

Run: python analysis_scripts/quantile_threshold_control.py

A radius h_k(q) applied to every baseline-negative action switches exactly q of
those actions (in the ideal sign-preserving, unclipped, monotone toy). This is
NOT the mean action-specific minimum control among the easiest q fraction.
No finite radius covers 100% of a Gaussian-tailed population; plot q < 1.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.special import ndtri
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from quantile_conditioned_control import load_schedule, transport_steps

ROOT = Path(__file__).resolve().parents[1]


def calculate(K=20):
    schedule = load_schedule(K)
    q = np.r_[np.linspace(.005,.995,397)]
    zq = ndtri((1.+q)/2.)
    h = transport_steps(zq, schedule)
    scales = np.asarray([rec[3] for rec in schedule], dtype=float)
    w = h / scales[:,None]
    return schedule, q, h, w


def verify(schedule,q,h,w):
    # Positive, increasing and quantile-ordered as a well-defined CDF inverse.
    assert np.all(h>0) and np.all(np.diff(h,axis=1)>0)
    assert np.all(w>0) and np.all(np.diff(w,axis=1)>0)
    # Independently tabulated exact 10/50/90 quantiles in validated study.
    with (ROOT/'data/minimum_control.csv').open() as f:
        rows = {(int(r['k']),int(r['K'])):r for r in csv.DictReader(f)
                if r['model']=='primary'}
    for k in [0,11,19]:
        for frac in (.10,.50,.90):
            zval=ndtri((1+frac)/2)
            hv=transport_steps(np.asarray([zval]),schedule)[k,0]
            r=rows[(k,20)]
            assert abs(hv-float(r[f'q{int(frac*100)}_physical']))<2e-9,(k,frac,hv)
            assert abs(hv/schedule[k][3]-float(r[f'q{int(frac*100)}_noise']))<2e-8,(k,frac)
    # Verify the exact switching probability from standard-normal initial noise.
    # For a negative draw, 2 Phi(z_q)-1=q by construction.
    from scipy.special import ndtr
    assert np.max(abs((2*ndtr(ndtri((1+q)/2))-1)-q))<1e-12
    # Uniform-noise radius should favor step 0 for this particular toy.
    assert np.all(np.argmin(w,axis=0)==0)
    print('PASS: quantile threshold inverse, monotonicity and original q10/q50/q90 tests')


def save(schedule,q,h,w):
    with (ROOT/'data/quantile_threshold_control.csv').open('w',newline='') as f:
        names=['k','t','alpha_bar','q','physical_radius','noise_radius',
            'is_physical_minimizer','is_noise_minimizer']
        wr=csv.DictWriter(f,fieldnames=names); wr.writeheader()
        best_h=np.argmin(h,axis=0);best_w=np.argmin(w,axis=0)
        for i,(k,t,a,c) in enumerate(schedule):
            for j,frac in enumerate(q):
                wr.writerow({'k':k,'t':t,'alpha_bar':f'{a:.12g}',
                    'q':f'{frac:.8g}', 'physical_radius':f'{h[i,j]:.12g}',
                    'noise_radius':f'{w[i,j]:.12g}',
                    'is_physical_minimizer':int(i==best_h[j]),
                    'is_noise_minimizer':int(i==best_w[j])})
    samples=(.10,.25,.50,.75,.90,.99)
    with (ROOT/'data/quantile_threshold_summary.csv').open('w',newline='') as f:
        names=['q','k_best','t_best','alpha_best','minimum_physical_radius',
               'k_best_noise','minimum_noise_radius','k0_radius_h','k11_radius_h','k19_radius_h']
        wr=csv.DictWriter(f,fieldnames=names);wr.writeheader()
        for frac in samples:
            hi=transport_steps(np.asarray([ndtri((1+frac)/2)]),schedule)[:,0]
            wi=hi/np.asarray([r[3] for r in schedule]); b=int(np.argmin(hi));b2=int(np.argmin(wi))
            wr.writerow({'q':frac,'k_best':b,'t_best':schedule[b][1],
                'alpha_best':schedule[b][2], 'minimum_physical_radius':hi[b],
                'k_best_noise':b2,'minimum_noise_radius':wi[b2],
                'k0_radius_h':hi[0],'k11_radius_h':hi[11],'k19_radius_h':hi[19]})
            print(f'q={frac:.0%}, best physical k={b}, h={hi[b]:.5f}; best noise k={b2}, w={wi[b2]:.5f}')


def visualize(schedule,q,h,w):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
        'axes.titlesize':12,'axes.labelsize':10,'savefig.dpi':200})
    palette={0:'#6f8495',11:'#2266a6',19:'#ce783e'}
    fig,ax=plt.subplots(1,2,figsize=(11,4.05),constrained_layout=True)
    for k in [0,11,19]:
        label=f'k={k} (t={schedule[k][1]})'
        ax[0].plot(q*100,h[k],lw=2.2,label=label,color=palette[k])
        ax[1].plot(q*100,w[k],lw=2.2,label=label,color=palette[k])
    ax[0].plot(q*100,np.min(h,axis=0),color='#278270',lw=2,ls='--',label='Best step for each q')
    ax[1].plot(q*100,np.min(w,axis=0),color='#278270',lw=2,ls='--',label='Best step for each q')
    for a,t in zip(ax,['Physical input displacement','Noise-space kick']):
        a.set(xlabel='Fraction of baseline-negative actions rescued, q (%)',
              title=t,xlim=(0,100))
        a.set_xticks([0,10,25,50,75,90,99]);a.grid(alpha=.18)
        a.legend(frameon=False,fontsize=8,loc='upper left')
    ax[0].set_ylabel('Required uniform physical radius $h_k(q)$')
    ax[1].set(ylabel='Required uniform noise radius $w_k(q)$ (log scale)',yscale='log')
    fig.savefig(ROOT/'figures/quantile_threshold_curves.png',bbox_inches='tight')
    plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(11.0,4.05),constrained_layout=True,width_ratios=[1.35,1.0])
    # Step index is discrete even though each quantile curve is smooth.
    im=ax[0].imshow(h,origin='lower',aspect='auto',
         extent=[q[0]*100,q[-1]*100,-.5,len(schedule)-.5],
         interpolation='nearest',cmap='viridis')
    best=h.argmin(axis=0)
    ax[0].plot(q*100,best,color='white',lw=2,label='Minimizing step')
    ax[0].set(xlabel='Rescued negative-action fraction, q (%)',
        ylabel='DDIM intervention input step k',title='Physical radius threshold by step and fraction')
    ax[0].set_yticks([0,4,8,11,15,19]);ax[0].legend(fontsize=8,loc='upper left',framealpha=.85)
    fig.colorbar(im,ax=ax[0],shrink=.82,pad=.02).set_label('Minimum uniform physical radius')
    ax[1].step(q*100,best,where='mid',color='#2266a6',lw=2)
    ax[1].set(xlabel='Rescued negative-action fraction, q (%)',
        ylabel='Best uniform physical-radius step k',title='Optimal step for a fixed rescue fraction',
        xlim=(0,100),ylim=(-.6,19.6))
    ax[1].set_yticks([0,4,8,11,12,14,16,19]);ax[1].grid(alpha=.2)
    fig.savefig(ROOT/'figures/quantile_threshold_optimal_timing.png',bbox_inches='tight')
    plt.close(fig)


def main():
    schedule,q,h,w=calculate()
    verify(schedule,q,h,w)
    save(schedule,q,h,w)
    visualize(schedule,q,h,w)
    print('Saved continuous quantile-threshold CSVs and figures for q < 100%')

if __name__=='__main__':
    main()
