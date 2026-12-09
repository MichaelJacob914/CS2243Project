import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
HERE=Path(__file__).resolve().parent
x=pd.read_csv(HERE/'summary.csv')
f=pd.read_csv(HERE/'adaptive_standardized.csv')
sub=x[(x.K==20)&(x.units=='physical')&(x.radius==.02)].sort_values('m2')
frm=f[f.K==20].sort_values('m2')
fig,ax=plt.subplots(2,1,figsize=(8.7,7),sharex=True,gridspec_kw={'height_ratios':[1.2,1]})
ax[0].plot(sub.m2,sub.k_ddim,'o-',label='Finite-DDIM best step: physical h=0.02')
ax[0].plot(frm.m2,frm.sign_resolution_k50,'s--',label='Forward sign resolution reaches 50%')
ax[0].axhline(0,linestyle=':',label='Best noise-space step: k=0')
ax[0].set_ylabel('Reverse sampling step k (20 steps)');ax[0].set_ylim(-.8,20);ax[0].grid(alpha=.25);ax[0].legend(fontsize=8)
ax[1].plot(sub.m2,sub.dd_vs_early_pp,'o-',label='Gain over initial step')
ax[1].plot(sub.m2,sub.dd_vs_second_pp,'s--',label='Gain over second-best step')
ax[1].set_xlabel(r'Mixture strength $m^2$ ($\tau^2=1-m^2$)')
ax[1].set_ylabel('Unconditional reward difference (pp)');ax[1].grid(alpha=.25);ax[1].legend(fontsize=8)
fig.suptitle('Unit-variance mixtures: steering timing and practical effect size',fontsize=13)
fig.tight_layout();fig.savefig(HERE/'standardized_summary.png',dpi=190);plt.close(fig)
