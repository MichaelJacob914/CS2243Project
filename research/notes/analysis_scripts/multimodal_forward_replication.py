"""Show multiway exact forward-law gain vs replicated finite-DDIM samples."""
import csv
import numpy as np
from multimodal_exact_score_sweep import run_cfg, DATA,FIGS
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt

cases=[('fixed_rho',2,.6),('fixed_rho',8,.6),('matched_center_distance',16,3/32)]
seeds=(2401,2402,2403,2404,2405)
all_rows=[]
fig,axs=plt.subplots(1,3,figsize=(12,3.6),sharex=True)
for ax,(grp,M,rho) in zip(axs,cases):
    vals=[];fw=None
    for seed in seeds:
        rr=run_cfg(M,rho,h_values=(.5,),n=65536,seed=seed)
        rr=sorted([r for r in rr if r['budget']=='physical'],key=lambda r:r['k'])
        if fw is None:fw=np.array([r['forward_exact_gain_pp'] for r in rr])
        vals.append([r['gain_pp'] for r in rr])
        for r in rr:all_rows.append(dict(group=grp,modes=M,active_dim=M-1,rho=rho,seed=seed,k=r['k'],
                                       forward_exact_gain_pp=r['forward_exact_gain_pp'],sampled_ddim_gain_pp=r['gain_pp']))
    vals=np.array(vals);mu=vals.mean(axis=0); sd=vals.std(axis=0,ddof=1)
    ax.plot(range(20),fw,label='Exact forward law',lw=2)
    ax.plot(range(20),mu,label='Finite-DDIM sample mean',lw=1.8,ls='--')
    ax.fill_between(range(20),mu-sd,mu+sd,color='tab:orange',alpha=.2,label='Scramble SD')
    ax.set_title(f'{M} modes, {M-1}D, rho={rho:.3f}')
    ax.grid(alpha=.2);ax.set_xlabel('DDIM step k')
axs[0].set_ylabel('Target gain (pp)')
axs[2].legend(fontsize=7)
fig.suptitle('Exact forward vs sampled DDIM (5 independent Sobol scrambles, 65,536 each), h=0.5',y=1.01)
fig.tight_layout()
fig.savefig(FIGS/'multimodal_forward_vs_ddim.png',dpi=180,bbox_inches='tight')
plt.close(fig)
with (DATA/'multimodal_forward_replications.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(all_rows[0]));w.writeheader();w.writerows(all_rows)
print('Saved',len(all_rows),'per-case and per-seed comparisons')
