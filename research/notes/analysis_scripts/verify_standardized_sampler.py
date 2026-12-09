"""Direct repository torch sampler check for paired empirical prefix classifications.
Requires original repository mounted at its local path, not needed in Overleaf.
"""
import os, sys
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('CS2243_REPO', str(Path(__file__).resolve().parents[2]))).resolve()
if not (ROOT / 'adsrl' / 'sampler.py').exists():
    raise SystemExit('Set CS2243_REPO to the CS2243Project root to use the original PyTorch DDIM sampler')
sys.path[:0]=[str(ROOT),str(ROOT/'scripts/exp14'),str(ROOT/'research/toy_experiments/mixture/src')]
from kernel import Predictor, model, execute
from law import Law
from standardized_empirical_comparison import prefixes

rng=np.random.default_rng(4127)
z=rng.standard_normal(4096)
checks=0
for m2 in [0.,.3,.8]:
  for K in [8,20]:
    law=Law(m2,1-m2)
    pred=Predictor(law,model(law,K))
    xs=prefixes(z,pred.a,m2)
    ks=[0,K//2,K-1]
    for k in ks:
      for units,rad in [('physical',.02),('physical',.1),('noise',.1)]:
        h=rad if units=='physical' else rad*pred.scale[k]
        expected=(xs[k]<0)&(xs[k]+h>0)
        w=h/pred.scale[k]
        sampled=execute(pred.mod,z,k,w,True)
        base=(z>0)
        actual=(~base)&(sampled>0)
        mismatches=np.count_nonzero(expected!=actual)
        assert mismatches==0,(m2,K,k,units,rad,mismatches)
        checks+=1
print(f'Repository DDIM execution validated: {checks} cases x {len(z)} paired initial draws; zero sign-switch mismatches')
