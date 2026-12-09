#!/usr/bin/env python3
"""Small exact-score multimodal DDIM study using the existing CS2243 cosine schedule.

Equal-weight regular-simplex Gaussian mixtures (M modes in d=M-1 active coordinates),
with Cov(X)=I. An optional background of independent Gaussian coordinates does not
change the task target boundary; this is a controlled ambient-dimension check.

The outcome is a nearest-center target decision, not an environment reward.
One positive, task-aligned input shift is applied at a single denoising step.
The same initial Sobol normals are coupled across all steps/budgets for each setting.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri
from scipy.integrate import quad
from scipy.linalg import null_space
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
FIGS = ROOT / 'figures'
DATA.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)


def make_centers(M, rho):
    Q = null_space(np.ones((1, M)))
    centers = np.sqrt(M*rho) * Q
    assert np.allclose(centers.mean(0), 0, atol=1e-12)
    assert np.allclose(centers.T @ centers / M, rho*np.eye(M-1), atol=1e-10)
    return centers


def forward_target_gain(a, rho, M, h):
    """Exact forward-law target-mode gain via one-dimensional Gaussian quadrature.

    Conditional on generating label j, the M Voronoi logits have a common
    shift plus i.i.d. N(0,1) terms, true-mode boost A and target kick H.
    """
    from numpy.polynomial.hermite import hermgauss
    x,w = hermgauss(72)
    z=np.sqrt(2)*x
    v=1-a*rho
    A=math.sqrt(a*M*rho/v)
    H=h*math.sqrt(M/((M-1)*v))
    F1=np.sum(w*ndtr(z+A+H)**(M-1))/np.sqrt(np.pi)
    F2=np.sum(w*ndtr(z+H-A)*ndtr(z+H)**(M-2))/np.sqrt(np.pi)
    return (F1+(M-1)*F2)/M-1/M

def sigmoid_routing(a, rho, M):
    """Bayes accuracy of correctly identifying generating mixture component from forward-noised Y.
    Normalized pairwise separation: Δ²(a)=2*M*a*rho / (1-a*rho).
    accuracy = Ez[ Φ(z + sqrt(a*M*rho/(1-a*rho)))^(M-1) ].
    """
    if a == 0: return 1/M
    c = math.sqrt(a*M*rho/(1-a*rho))
    return quad(lambda z: np.exp(-z*z/2)/np.sqrt(2*np.pi) * ndtr(z+c)**(M-1), -10, 10, epsabs=1e-9)[0]


def clean_estimate(y, a, centers, rho):
    v=1-a*rho
    # All simplex centers have equal squared norm, so squared-distance terms cancel.
    logits = (math.sqrt(a)/v) * (y @ centers.T)
    logits -= logits.max(axis=1,keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1,keepdims=True)
    cpost = weights @ centers
    return math.sqrt(a)*(1-rho)/v*y + (1-a)/v*cpost


def update(y, a, b, centers, rho):
    x0=clean_estimate(y,a,centers,rho)
    eps=(y-math.sqrt(a)*x0)/math.sqrt(1-a)
    return math.sqrt(b)*x0+math.sqrt(max(0,1-b))*eps


def schedule(K=20):
    src = DATA/'schedule.csv'
    rows=list(csv.DictReader(src.open()))
    pts=[r for r in rows if int(r['K'])==K]
    assert len(pts)==K
    return np.array([float(r['alpha_bar']) for r in pts]), [int(r['t']) for r in pts]


def sample_sobol(n, d, seed):
    assert n & (n-1) == 0
    u=qmc.Sobol(d=d, scramble=True, seed=seed).random_base2(int(math.log2(n)))
    return ndtri(np.clip(u, 1e-14, 1-1e-14))


def run_cfg(M,rho,h_values=(.2,.5),n=32768,seed=1024,K=20):
    centers=make_centers(M,rho)
    d=M-1
    alpha,times=schedule(K)
    z=sample_sobol(n,d,seed)
    target=(centers[0]/np.linalg.norm(centers[0])).copy()
    # Exact DDIM update preserves simplex Voronoi decisions: verify throughout.
    classes0 = np.argmax(z @ centers.T, axis=1)
    y=z.copy()
    vals=[]
    for k,(a,t) in enumerate(zip(alpha,times)):
        classes=np.argmax(y @ centers.T,axis=1)
        drift=int(np.count_nonzero(classes!=classes0))
        if drift: raise AssertionError(f'Unsteered decision not preserved (M={M}, rho={rho}, k={k}): {drift}')
        for h in h_values:
            for budget in ('physical','noise'):
                actual_h=h if budget=='physical' else (h if k==0 else h*math.sqrt(1-a))
                steered = np.argmax((y+actual_h*target)@centers.T,axis=1)
                loss=np.count_nonzero((classes0==0)&(steered!=0))
                if loss: raise AssertionError('Task aligned control should not unselect target')
                switched=((classes0!=0)&(steered==0))
                rate=switched.mean()
                # Binomial uncertainty not used for comparisons between k; paired bootstrap needed for differences.
                vals.append(dict(modes=M,active_dim=d,ambient_dim=d,rho=rho,clean_distance_sq=2*M*rho,
                    K=K,k=k,training_t=t,alpha=a,seed=seed,samples=n,budget=budget,radius=h,
                    input_displacement=actual_h,baseline_success=(classes0==0).mean(),gain=rate,
                    gain_pp=100*rate,success=(steered==0).mean(),conditional_rescue=rate/(1-(classes0==0).mean()),
                    se_pointwise_pp=100*math.sqrt(max(0,rate*(1-rate))/n),
                    forward_bayes_accuracy=sigmoid_routing(a,rho,M),
                    forward_pairwise_mahal_sq=2*M*a*rho/(1-a*rho),
                    forward_exact_gain_pp=100*forward_target_gain(a,rho,M,actual_h)))
        b=alpha[k+1] if k+1<K else 1.
        y=update(y,a,b,centers,rho)
    return vals


def suffix_verify(M, rho, k, n=512, seed=12345, h=.5):
    C=make_centers(M,rho); d=M-1
    alpha,_=schedule(20)
    y=sample_sobol(1024,d,seed)[:n]
    for j in range(k):
        y=update(y,alpha[j],alpha[j+1],C,rho)
    u=C[0]/np.linalg.norm(C[0]); yp=y+h*u
    early_cls=np.argmax(yp@C.T,axis=1)
    for j in range(k,20):
        yp=update(yp,alpha[j],alpha[j+1] if j+1<20 else 1.,C,rho)
    last_cls=np.argmax(yp@C.T,axis=1)
    return int(np.count_nonzero(early_cls!=last_cls))


def write_rows(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def check_forward_binary():
    for a in [.01,.3,.7,.95]:
        for h in [.02,.2,.5]:
            rho=.6;v=1-a*rho;u=math.sqrt(a*rho)
            exact=.5*(ndtr((h-u)/math.sqrt(v))+ndtr((h+u)/math.sqrt(v))-1)
            got=forward_target_gain(a,rho,2,h)
            assert abs(got-exact)<1e-12, (a,h,got,exact)

def main():
    check_forward_binary()
    parser=argparse.ArgumentParser()
    parser.add_argument('--samples',type=int,default=32768)
    parser.add_argument('--seed',type=int,default=1024)
    args=parser.parse_args()
    # Fixed explained variance across growing number of components; pairwise separation changes.
    fixed=[(M,.6,'fixed_rho') for M in [2,3,4,8,16]]
    # Equal clean pairwise center distance squared = 3, so rho=3/(2M).
    matched=[(M,3/(2*M),'matched_center_distance') for M in [2,3,4,8,16]]
    # Two additional low/high separation controls at fixed M=4.
    extra=[(4,.25,'low_separation'),(4,.85,'high_separation')]
    all_rows=[]
    for M,rho,group in fixed+matched+extra:
        print(f'Running M={M}, rho={rho:.5f}, group={group}',flush=True)
        out=run_cfg(M,rho,n=args.samples,seed=args.seed)
        for r in out:r['group']=group
        all_rows.extend(out)
        for k in [0,5,11,19]:
            bad=suffix_verify(M,rho,k)
            assert bad==0, f'Voronoi preservation failed M={M}, rho={rho}, k={k}, mismatches {bad}'
    write_rows(DATA/'multimodal_sweep.csv',all_rows)
    summary=[]
    for M,rho,group in fixed+matched+extra:
        for budget in ('physical','noise'):
            for radius in (.2,.5):
                rr=[r for r in all_rows if r['modes']==M and abs(r['rho']-rho)<1e-10 and r['group']==group and r['budget']==budget and abs(r['radius']-radius)<1e-10]
                best=max(rr,key=lambda r:r['gain'])
                early=rr[0]
                # Paired rank winner is a sample estimate; do not claim exact optimality.
                summary.append(dict(group=group,modes=M,active_dim=M-1,rho=rho,clean_distance_sq=2*M*rho,
                    budget=budget,radius=radius,samples=args.samples,seed=args.seed,empirical_best_k=best['k'],
                    empirical_best_t=best['training_t'],best_gain_pp=best['gain_pp'],
                    early_gain_pp=early['gain_pp'],gain_over_early_pp=best['gain_pp']-early['gain_pp'],
                    forward_bayes_accuracy_at_best=best['forward_bayes_accuracy'],
                    forward_best_k=max(rr,key=lambda r:r['forward_exact_gain_pp'])['k'],
                    forward_gain_at_ddim_best_pp=best['forward_exact_gain_pp']))
    write_rows(DATA/'multimodal_summary.csv',summary)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(2,2,figsize=(11,7.5),sharex=True)
    for col,grp in enumerate(['fixed_rho','matched_center_distance']):
        for row,rad in enumerate([.2,.5]):
            ax=axs[row,col]
            for M in [2,3,4,8,16]:
                r=[x for x in all_rows if x['group']==grp and x['modes']==M and x['radius']==rad and x['budget']=='physical']
                ax.plot([x['k'] for x in r], [x['gain_pp'] for x in r],label=f'{M} modes ({M-1}D)',lw=1.6,marker='.',ms=3)
            ax.set_ylabel('Unconditional target gain (pp)')
            ax.grid(alpha=.2)
            if row==0:ax.set_title('Fixed per-coordinate mixture variance' if col==0 else 'Matched clean pairwise center distance')
            if row==1:ax.set_xlabel('DDIM intervention index k (0=noisiest)')
            ax.text(.02,.95,f'Physical radius h={rad}',transform=ax.transAxes,va='top',fontsize=9)
            if row==0 and col==0:ax.legend(fontsize=8,ncol=2,loc='center left',bbox_to_anchor=(0,.64))
    fig.suptitle('Exact-score standardized multimodal DDIM: direct sampled target gains',y=.99)
    fig.tight_layout(rect=(0,0,1,.96))
    fig.savefig(FIGS/'multimodal_steering.png',dpi=180)
    plt.close(fig)

    # Bayes identifiability vs DDIM optima, avoiding implicit semantic-window claims.
    fig,axs=plt.subplots(1,2,figsize=(11,4),sharex=True)
    alpha,_=schedule(20)
    for i,grp in enumerate(['fixed_rho','matched_center_distance']):
        ax=axs[i]
        for M in [2,3,4,8,16]:
            rr=[r for r in all_rows if r['group']==grp and r['modes']==M and r['radius']==.2 and r['budget']=='physical']
            bayes=[r['forward_bayes_accuracy'] for r in rr]
            relative=(np.array(bayes)-1/M)/(1-1/M)
            l=ax.plot(range(20),relative,label=f'M={M}',lw=1.6)[0]
            best=max(rr,key=lambda r:r['gain'])
            ax.axvline(best['k'],color=l.get_color(),alpha=.19,lw=1.3)
        ax.grid(alpha=.2);ax.set_ylim(-.03,1.03)
        ax.set_title('Fixed rho' if i==0 else 'Matched clean pairwise distance')
        ax.set_xlabel('DDIM k (vertical lines: sampled best physical h=0.2)')
        if i==0:ax.set_ylabel('Normalized Bayes label accuracy (forward law)')
    axs[1].legend(fontsize=8,loc='lower right')
    fig.tight_layout()
    fig.savefig(FIGS/'multimodal_separability.png',dpi=180)
    plt.close(fig)

    # Same geometry but noise budget: verify that results need not match physical timing.
    fig,axs=plt.subplots(1,2,figsize=(11,4),sharex=True)
    for i,grp in enumerate(['fixed_rho','matched_center_distance']):
        ax=axs[i]
        for M in [2,3,4,8,16]:
            rr=[r for r in all_rows if r['group']==grp and r['modes']==M and r['radius']==.5 and r['budget']=='noise']
            ax.plot([r['k'] for r in rr],[r['gain_pp'] for r in rr],label=f'M={M}',lw=1.5)
        ax.grid(alpha=.2);ax.set_xlabel('DDIM k')
        ax.set_title('Fixed rho' if i==0 else 'Matched center separation')
        if i==0:ax.set_ylabel('Target gain (pp); fixed noise kick w=0.5')
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS/'multimodal_noise.png',dpi=180)
    plt.close(fig)

    fig,axs=plt.subplots(1,3,figsize=(12,3.6),sharex=True)
    for ax,(group,M,rho) in zip(axs,[('fixed_rho',2,.6),('fixed_rho',8,.6),('matched_center_distance',16,3/(2*16))]):
        rr=[r for r in all_rows if r['group']==group and r['modes']==M and r['radius']==.5 and r['budget']=='physical']
        ax.plot([r['k'] for r in rr],[r['forward_exact_gain_pp'] for r in rr],label='Exact forward',lw=2)
        ax.plot([r['k'] for r in rr],[r['gain_pp'] for r in rr],label='Sampled finite DDIM',lw=2,ls='--')
        ax.set_title(f'{M} modes, {M-1}D, rho={rho:.3f}')
        ax.grid(alpha=.2);ax.set_xlabel('DDIM step k')
    axs[0].set_ylabel('Unconditional target gain (pp)')
    axs[-1].legend(fontsize=8)
    fig.suptitle('Same alpha levels: exact forward-law quadrature vs finite-DDIM paired samples, h=0.5',y=1.01)
    fig.tight_layout()
    fig.savefig(FIGS/'multimodal_forward_vs_ddim.png',dpi=180,bbox_inches='tight')
    plt.close(fig)

    # Rotational/background dimension exactness test, not a "high-D success" claim.
    # Ambient d=32, M=8 simplex active dimension 7. The rest of data dimensions are N(0,1),
    # independently of the mode, with exact score. The Voronoi winner is unchanged by them.
    M,rho=8,.6
    C=make_centers(M,rho); z=sample_sobol(1024,32,145)
    np.random.seed(145)
    R,_=np.linalg.qr(np.random.normal(size=(32,32)))
    C_ambient=np.zeros((M,32)); C_ambient[:,:7]=C
    C_rot=C_ambient@R
    u=np.zeros(32);u[:7]=C[0]/np.linalg.norm(C[0])
    for h in [0.,.2,.5]:
        x=z+h*u
        ref=np.argmax(x[:,:7]@C.T,axis=1)
        rotated=np.argmax((x@R)@C_rot.T,axis=1)
        assert np.array_equal(ref,rotated)
    assert np.allclose(C_rot@C_rot.T,C_ambient@C_ambient.T,atol=1e-10)
    a,_=schedule(20)
    y_act=z[:,:7].copy(); y_bg=z[:,7:].copy()
    bg_factors=[]
    for j in range(20):
        bb=a[j+1] if j<19 else 1.0
        factor=math.sqrt(a[j]*bb)+math.sqrt((1-a[j])*(1-bb))
        bg_factors.append(factor)
        y_act=update(y_act,a[j],bb,C,rho)
        y_bg*=factor
    # This is a unit-variance ambient data model with 7D decision signal + 25D Gaussian background.
    assert y_bg.shape==(1024,25)
    assert all(x>0 for x in bg_factors)
    for h in [0.,.2,.5]:
        val=np.column_stack([y_act+h*u[:7],y_bg])
        base=np.argmax((y_act+h*u[:7])@C.T,axis=1)
        ext=np.argmax(val@C_ambient.T,axis=1)
        rot=np.argmax((val@R)@C_rot.T,axis=1)
        assert np.array_equal(base,ext) and np.array_equal(base,rot)
    (DATA/'multimodal_ambient_control.json').write_text(json.dumps(dict(modes=M,active_dim=7,ambient_dim=32,
      normalized_total_covariance=True,neutral_gaussian_dimensions=25,
      exact_target_decision_invariance_to_background=True,
      exact_target_decision_invariance_to_rotation=True,
      pilot_draws=1024),indent=2))
    assert all(x>0 for x in bg_factors)
    print('Saved experiment and figures to:', ROOT)
    print('Main summary for physical h=0.2:')
    for r in summary:
        if r['budget']=='physical' and r['radius']==.2:
            print(f" {r['group']:25s} M={r['modes']:2d}, rho={r['rho']:.3f}, best k={r['empirical_best_k']:2d}, gain={r['best_gain_pp']:.3f}pp, over k0={r['gain_over_early_pp']:.3f}pp")

if __name__=='__main__':main()
