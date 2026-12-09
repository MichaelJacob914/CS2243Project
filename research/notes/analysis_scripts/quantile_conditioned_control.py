"""Quantile-conditioned exact minimum sign-switch control, finite DDIM toy.

Standalone numerical script: requires NumPy, SciPy, Matplotlib, and the
included data/schedule.csv (no PyTorch/robot-policy code required).

The deterministic DDIM prefix map is copied algebraically from
mixture/src/law.py and mixture/src/kernel.py; all clip settings are OFF.
It computes expectation conditional on the easiest q fraction of baseline-
negative actions, where each receives its own minimal directed kick.
"""
from pathlib import Path
import csv
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.integrate import cumulative_trapezoid, quad
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import colors

ROOT = Path(__file__).resolve().parents[1]
M2, TAU2 = .45, .25


def load_schedule(K=20):
    with (ROOT / 'data' / 'schedule.csv').open() as f:
        records=[r for r in csv.DictReader(f) if int(r['K']) == K]
    assert len(records) == K
    return [(int(r['k']), int(r['t']), float(r['alpha_bar']),
             float(r['physical_per_unit_noise_kick'])) for r in records]


def transport_steps(z, schedule):
    """Finite, unclipped DDIM prefix map T_k(z) for each input index k."""
    x=np.asarray(z, dtype=float).copy()
    states=[]
    for k,t,a,c in schedule:
        states.append(x.copy())
        b=schedule[k+1][2] if k+1<len(schedule) else 1.
        v=1.-a + a*TAU2
        u=np.sqrt(a*M2)
        clean=(np.sqrt(a)*TAU2*x+(1-a)*np.sqrt(M2)*np.tanh(u*x/v))/v
        eps=(x-np.sqrt(a)*clean)/np.sqrt(1-a)
        x=np.sqrt(b)*clean+np.sqrt(1-b)*eps
    return np.asarray(states)


def compute_curves(K=20, num_grid=30001):
    schedule=load_schedule(K)
    # Half-normal initial noise. Tail beyond z=9 has negligible mass.
    z=np.linspace(0,9,num_grid)
    y=transport_steps(z,schedule)
    density=np.sqrt(2/np.pi)*np.exp(-z*z/2)
    running=cumulative_trapezoid(y*density[None,:],z,axis=1,initial=0.)
    q=np.r_[np.linspace(.005,.995,397),1.]
    zq=np.empty_like(q)
    zq[:-1]=ndtri((1+q[:-1])/2)
    zq[-1]=9.
    cumul=np.asarray([np.interp(zq,z,row) for row in running])
    mean_h=cumul/q[None,:]
    scale=np.asarray([r[3] for r in schedule])
    mean_w=mean_h/scale[:,None]
    return schedule,z,y,running,q,mean_h,mean_w


def at_quantile(z,running,qv):
    if qv == 0: return np.zeros(len(running))
    zq=ndtri((1+qv)/2) if qv<1 else z[-1]
    return np.asarray([np.interp(zq,z,row) for row in running])


def save_tables(schedule,z,running,q,mean_h,mean_w):
    with (ROOT/'data/quantile_conditioned_control.csv').open('w',newline='') as f:
        names=['k','t','alpha_bar','q','mean_physical','mean_noise','is_physical_minimizer','is_noise_minimizer']
        wr=csv.DictWriter(f,fieldnames=names);wr.writeheader()
        best_h=mean_h.argmin(axis=0); best_w=mean_w.argmin(axis=0)
        for idx,(k,t,a,scale) in enumerate(schedule):
            for j,frac in enumerate(q):
                wr.writerow({'k':k,'t':t,'alpha_bar':f'{a:.12g}','q':f'{frac:.8g}',
                    'mean_physical':f'{mean_h[idx,j]:.10g}',
                    'mean_noise':f'{mean_w[idx,j]:.10g}',
                    'is_physical_minimizer':int(best_h[j]==idx),
                    'is_noise_minimizer':int(best_w[j]==idx)})
    samples=[.10,.25,.50,.75,.90,1.]
    with (ROOT/'data/quantile_conditioned_summary.csv').open('w',newline='') as f:
        names=['q','k_best','t_best','alpha_best','minimum_mean_physical','k_best_noise',
               'minimum_mean_noise','k0_mean_h','k11_mean_h','k19_mean_h']
        wr=csv.DictWriter(f,fieldnames=names);wr.writeheader()
        for frac in samples:
            integral=at_quantile(z,running,frac)
            avg=integral/frac
            ns=avg / np.asarray([r[3] for r in schedule]); kmin=int(np.argmin(avg));kwn=int(np.argmin(ns))
            row={'q':frac,'k_best':kmin,'t_best':schedule[kmin][1],
                 'alpha_best':schedule[kmin][2],
                 'minimum_mean_physical':avg[kmin],'k_best_noise':kwn,
                 'minimum_mean_noise':ns[kwn],
                 'k0_mean_h':avg[0],'k11_mean_h':avg[11],'k19_mean_h':avg[19]}
            wr.writerow(row)
            print('cumulative',frac,'best k',kmin,'best h',avg[kmin],'noise k',kwn, 'k0/k11/k19',avg[[0,11,19]])
    bands=[(0,.10),(.10,.50),(.50,.90),(.90,1.)]
    with (ROOT/'data/quantile_bins.csv').open('w',newline='') as f:
        names=['q_lo','q_hi','k_best','t_best','minimum_mean_physical','k0','k11','k19']
        wr=csv.DictWriter(f,fieldnames=names);wr.writeheader()
        for lo,hi in bands:
            avg=(at_quantile(z,running,hi)-at_quantile(z,running,lo))/(hi-lo)
            kmin=int(np.argmin(avg));wr.writerow({'q_lo':lo,'q_hi':hi,'k_best':kmin,
              't_best':schedule[kmin][1],'minimum_mean_physical':avg[kmin],
              'k0':avg[0], 'k11':avg[11], 'k19':avg[19]})
            print('band',lo,hi,'best k',kmin,'k0/k11/k19',avg[[0,11,19]])


def visualize(schedule,q,mean_h,mean_w):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'savefig.dpi':200,'axes.titlesize':12,'axes.labelsize':10})
    palette={0:'#6f8495',11:'#2266a6',19:'#ce783e'}
    fig,ax=plt.subplots(1,2,figsize=(11.0,4.0),constrained_layout=True)
    for k,label in [(0,'k=0 (t=95)'),(11,'k=11 (t=40)'),(19,'k=19 (t=0)')]:
        ax[0].plot(q*100,mean_h[k],lw=2.2,label=label,color=palette[k])
        ax[1].plot(q*100,mean_w[k],lw=2.2,label=label,color=palette[k])
    ax[0].plot(q*100,np.min(mean_h,axis=0),color='#278270',lw=2.0,ls='--',label='Best step for each q')
    ax[1].plot(q*100,np.min(mean_w,axis=0),color='#278270',lw=2,ls='--',label='Best step for each q')
    for a,title in zip(ax,['Physical input displacement','Noise-space kick']):
        a.set(xlabel='Easiest fraction of negative actions, q (%)',title=title,xlim=(0,100))
        a.set_xticks([0,10,25,50,75,90,100]);a.grid(alpha=.18)
        a.legend(fontsize=8,frameon=False,loc='upper left')
    ax[0].set_ylabel('Mean minimum individual control')
    ax[1].set(ylabel='Mean minimum noise kick (log scale)',yscale='log')
    fig.savefig(ROOT/'figures/quantile_mean_curves.png',bbox_inches='tight')
    plt.close(fig)

    fig,ax=plt.subplots(1,2,figsize=(11.0,4.0),constrained_layout=True,width_ratios=[1.35,1.0])
    # discrete rows k, dense in quantile q: faithful heatmap without interpolating k.
    im=ax[0].imshow(mean_h,origin='lower',aspect='auto',extent=[q[0]*100,q[-1]*100,-.5,len(schedule)-.5],
        interpolation='nearest',cmap='viridis')
    opt=mean_h.argmin(axis=0)
    ax[0].plot(q*100,opt,color='white',lw=2,label='Minimizing step')
    ax[0].set(xlabel='Easiest fraction, q (%)',ylabel='DDIM input step k',title='Mean physical control by step and fraction')
    ax[0].set_yticks([0,4,8,11,15,19]);ax[0].legend(loc='upper left',framealpha=.85,fontsize=8)
    cb=fig.colorbar(im,ax=ax[0],shrink=.82,pad=.02);cb.set_label('Average minimum physical displacement')
    ax[1].step(q*100,opt,where='mid',color='#2266a6',lw=2)
    ax[1].set(xlabel='Easiest fraction, q (%)',ylabel='Best physical-control step k',title='Optimal step changes with fraction',
              xlim=(0,100),ylim=(-.6,19.6))
    ax[1].set_yticks([0,4,8,11,12,14,16,19]);ax[1].grid(alpha=.2)
    fig.savefig(ROOT/'figures/quantile_optimal_timing.png',bbox_inches='tight')
    plt.close(fig)


def test_against_independent_quadrature(schedule,z,y,running,q,mean_h,mean_w):
    # Check numerical resolution and values previously obtained independently.
    for k in (0,11,19):
        for f in (.10,.50,.90,1.):
            zhi=ndtri((1+f)/2) if f<1 else 9.
            val,err=quad(lambda x: np.interp(x,z,y[k])*np.sqrt(2/np.pi)*np.exp(-x*x/2),
                         0,zhi,epsabs=1e-10,epsrel=1e-10,limit=100)
            est=at_quantile(z,running,f)[k]
            assert abs(val-est)<3e-7,(k,f,val,est)
        orig = list(csv.DictReader((ROOT/'data/minimum_control.csv').open()))
        row=next(r for r in orig if r['model']=='primary' and r['K']=='20' and r['k']==str(k))
        assert abs(mean_h[k,-1]-float(row['mean_physical']))<3e-7
        assert abs(mean_w[k,-1]-float(row['mean_noise']))<2e-5
    assert np.all(np.diff(mean_h,axis=1)>0),'Means must increase as harder actions enter'
    assert np.all(np.diff(mean_w,axis=1)>0),'Noise means monotonic in q'
    print('PASS: cumulative integrals vs independent quadrature and original mean-control results')


def main():
    schedule,z,y,running,q,mean_h,mean_w=compute_curves()
    test_against_independent_quadrature(schedule,z,y,running,q,mean_h,mean_w)
    save_tables(schedule,z,running,q,mean_h,mean_w)
    visualize(schedule,q,mean_h,mean_w)
    print('Saved quantile-conditioned CSVs and continuous figures')

if __name__=='__main__':main()
