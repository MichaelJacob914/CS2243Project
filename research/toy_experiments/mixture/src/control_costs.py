"""Exact control-to-sign-switch statistics for the Gaussian-mixture DDIM toy.

Run from `research/toy_experiments/mixture` with the original CS2243Project
repository available (see README): python src/control_costs.py

Outputs:
  results/minimum_control.csv
  figures/minimum_control_mean.png
  figures/minimum_control_fraction.png
The expectation is deterministic one-dimensional quadrature, not a sampled mean.
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.special import ndtri
from law import Law
from kernel import CFG, ROOT, Predictor, model
from schedule_axes import top_training_axis


def calculate(label, K):
    law = Law(*CFG["models"][label])
    mod = model(law,K,clipped=False)
    pred = Predictor(law,mod)
    rows = []
    for k in range(K):
        # Symmetry: conditioning on a negative base is a half-normal initial draw.
        mean_h, quad_err = quad(
            lambda z: float(pred.transport(z,0,k))
                     * np.sqrt(2/np.pi)*np.exp(-z*z/2),
            0, 9, epsabs=1e-10, epsrel=1e-10)
        scale = float(pred.scale[k])
        radii = {q:float(-pred.transport(ndtri((1-q)/2),0,k))
                 for q in (0.10,0.50,0.90)}
        # Exact conditional rescue probability under bounded noise kick w<=1.
        cap_rescue = 2*pred.gain(k,scale*CFG["max_noise_kick"])
        rows.append(dict(model=label, K=K,k=k, t=int(mod.ddim_t[k]), a=float(pred.a[k]),
            logsnr=float(np.log(pred.a[k]/(1-pred.a[k]))),
            input_noise_scale=scale, mean_physical=mean_h,
            mean_noise=mean_h/scale, quadrature_error=quad_err,
            q10_physical=radii[.10],q50_physical=radii[.50],q90_physical=radii[.90],
            q10_noise=radii[.10]/scale,q50_noise=radii[.50]/scale,
            q90_noise=radii[.90]/scale,
            rescue_at_noise_cap=cap_rescue))
    return rows


def plot(rows):
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                         "savefig.dpi":180})
    r=[z for z in rows if z['model']=='primary' and z['K']==20]
    k=np.array([z['k'] for z in r]);
    fig, ax=plt.subplots(1,2,figsize=(10.5,3.8),constrained_layout=True)
    ax[0].plot(k,[z['mean_physical'] for z in r],color='#2563a4',lw=2.2,marker='o',ms=3.5)
    ax[0].axvline(11,color='#999999',lw=1,ls='--',label='Best small physical kick: k=11')
    ax[0].set(ylabel='Mean minimum physical displacement',xlabel='DDIM intervention step k',title='Physical displacement')
    ax[0].legend(frameon=False,fontsize=8,loc='best')
    ax[1].plot(k,[z['mean_noise'] for z in r],color='#b65b26',lw=2.2,marker='o',ms=3.5)
    ax[1].axhline(1,color='#ad2431',ls='--',lw=1,label='Reference noise cap w=1')
    ax[1].set(ylabel='Mean minimum noise-space kick (log scale)',xlabel='DDIM intervention step k',title='Noise-space intervention',yscale='log')
    ax[1].legend(frameon=False,fontsize=8)
    times = np.array([z['t'] for z in r])
    for a in ax: a.set_xticks([0,4,8,11,15,19]);a.grid(alpha=.18);top_training_axis(a, times)
    fig.savefig(ROOT/'figures/minimum_control_mean.png',bbox_inches='tight'); plt.close(fig)

    fig, ax=plt.subplots(1,2,figsize=(10.5,4.1),constrained_layout=True)
    cols=['#177a6f','#2563a4','#b65b26']
    for q,c in zip([10,50,90],cols):
        ax[0].plot(k,[z[f'q{q}_physical'] for z in r],label=f'Rescue {q}% of negatives',color=c,lw=2,marker='o',ms=3.2)
        ax[1].plot(k,[z[f'q{q}_noise'] for z in r],label=f'Rescue {q}% of negatives',color=c,lw=2,marker='o',ms=3.2)
    ax[0].axvline(11,color='#999999',lw=1,ls='--')
    ax[0].set(title='Required physical radius',ylabel='Minimum physical radius',xlabel='DDIM intervention step k')
    ax[1].axhline(1,color='#ad2431',lw=1,ls='--',label='Noise cap w=1')
    ax[1].set(title='Required noise-space radius',ylabel='Minimum noise radius (log scale)',xlabel='DDIM intervention step k',yscale='log')
    times = np.array([z['t'] for z in r])
    for a in ax: a.set_xticks([0,4,8,11,15,19]);a.grid(alpha=.18);top_training_axis(a, times);a.legend(fontsize=7.5,frameon=False,loc='best')
    fig.savefig(ROOT/'figures/minimum_control_fraction.png',bbox_inches='tight');plt.close(fig)


def main():
    rows=[]
    for name in CFG['models']:
        for K in CFG['steps']:
            rows += calculate(name,K)
    out=ROOT/'results/minimum_control.csv'
    with out.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    schedule_rows=[]
    for K in CFG['steps']:
        mod=model(Law(*CFG['models']['primary']),K,clipped=False)
        for k in range(K):
            a=float(mod.ddim_alphas[k])
            schedule_rows.append(dict(K=K,k=k,t=int(mod.ddim_t[k]),
                alpha_bar=a,log_snr=float(np.log(a/(1-a))),
                physical_per_unit_noise_kick=(1.0 if k==0 else float(np.sqrt(1-a)))))
    with (ROOT/'results/schedule.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(schedule_rows[0]))
        writer.writeheader();writer.writerows(schedule_rows)
    plot(rows)
    print('Saved:',out,ROOT/'results/schedule.csv', ROOT/'figures/minimum_control_mean.png', ROOT/'figures/minimum_control_fraction.png')

if __name__=='__main__':main()
