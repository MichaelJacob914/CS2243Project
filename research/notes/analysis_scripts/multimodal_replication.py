"""Held-out scrambled-Sobol replicates of prespecified step vs k=0 differences.
Selected step is determined by the main sweep (seed 1024), and not re-fit.
Output columns include independent scramble replicates; useful for exposing shallow ties.
"""
import csv
from pathlib import Path
import numpy as np
from multimodal_exact_score_sweep import run_cfg, DATA

rows=list(csv.DictReader((DATA/'multimodal_summary.csv').open()))
selected=[('fixed_rho',2,.6),('fixed_rho',4,.6),('fixed_rho',8,.6),('fixed_rho',16,.6),
          ('matched_center_distance',8,3/16),('matched_center_distance',16,3/32)]
out=[]
for group,M,rho in selected:
    main=[r for r in rows if r['group']==group and int(r['modes'])==M and abs(float(r['rho'])-rho)<1e-8 and r['budget']=='physical' and float(r['radius'])==.5]
    assert len(main)==1
    win=int(main[0]['empirical_best_k'])
    for seed in (2401,2402,2403,2404,2405):
        rr=run_cfg(M,rho,h_values=(.5,),n=65536,seed=seed)
        g0=next(r['gain_pp'] for r in rr if r['k']==0 and r['budget']=='physical')
        gw=next(r['gain_pp'] for r in rr if r['k']==win and r['budget']=='physical')
        out.append(dict(group=group,modes=M,active_dim=M-1,rho=rho,physical_radius=.5,
                        selected_k=win,replicate_seed=seed,initial_gain_pp=g0,selected_gain_pp=gw,
                        paired_delta_pp=gw-g0))
        print(group,M,seed,win,round(gw-g0,6),flush=True)
with (DATA/'multimodal_replication.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
print('--- aggregated---')
for group,M,rho in selected:
    x=np.array([r['paired_delta_pp'] for r in out if r['group']==group and r['modes']==M])
    print(group,M,'mean',x.mean(),'SD',x.std(ddof=1),'range',x.min(),x.max())
