"""Independent enumeration and replay; does not import fixed.py."""
from pathlib import Path
import json,itertools
import numpy as np
from scipy.stats import norm
H=Path(__file__).parent;O=H/'fixed_run';a=np.load(O/'grids.npz');B=np.array(list(itertools.product([0.,1.],repeat=5)));k=B.sum(1)
names=['orthogonal','overlap','pentagon_embedded','orthogonal_rotated'];max_formula=0;max_replay=0;max_pad=0;ties={};zstats={}
for name in names:
 w=a[f'W_{name}'];v=w/np.linalg.norm(w,axis=0);t=np.linalg.norm(w,axis=0)/2;mu=np.einsum('bi,ki,kj->bj',B,w,v)
 ties[name]=int(np.count_nonzero(abs(mu-t)<1e-12))
 theory=np.empty_like(a[f'theory_{name}'])
 for i,s in enumerate(a['sigma']):
  e=np.where(B==1,norm.cdf((t-mu)/s),norm.sf((t-mu)/s)).sum(1)
  ref=5*norm.cdf(-np.sqrt(.4)/(2*s))
  for j,p in enumerate(a['p']):theory[i,j]=p**k@(e*(1-p)**(5-k))-ref
 max_formula=max(max_formula,float(abs(theory-a[f'theory_{name}']).max()))
 se=a[f'se_{name}'];z=abs(a[f'simulation_{name}']-theory)/np.maximum(se,1e-12)
 zstats[name]=dict(max_standardized=float(z.max()),fraction_3se=float((z<=3).mean()))
for j,p in enumerate(a['p']):
 d=np.load(O/f'draws_{j:02d}.npz');b=d['bits'];z=d['noise'];reference=a['W_orthogonal'];refv=reference/np.linalg.norm(reference,axis=0);reft=np.linalg.norm(reference,axis=0)/2
 for i,s in enumerate(a['sigma']):
  r=(np.einsum('bk,ki->bi',b@reference.T+s*z[:,:5],refv)>reft)!=b
  for name in names:
   w=a[f'W_{name}'];v=w/np.linalg.norm(w,axis=0);t=np.linalg.norm(w,axis=0)/2
   pred=np.einsum('bk,ki->bi',b@w.T+s*z[:,:5],v)>t
   val=((pred!=b).sum(1)-r.sum(1)).mean();max_replay=max(max_replay,abs(val-a[f'simulation_{name}'][i,j]))
   wp=np.vstack([w,np.zeros((1,5))]);vp=np.vstack([v,np.zeros((1,5))]);padded=(b@wp.T+s*z)@vp>t
   max_pad=max(max_pad,int(np.count_nonzero(padded!=pred)))
assert max_formula<1e-12 and max_replay<1e-12 and max_pad==0
report=dict(status='verified',max_formula_difference=max_formula,max_simulation_replay_difference=float(max_replay),m6_padding_disagreements=max_pad,near_exact_clean_threshold_ties=ties,simulation_z=zstats,limitation='Grid cells reuse draws; fractions within 3SE are diagnostics, not simultaneous confidence statements. Pentagon clean threshold ties must be handled explicitly.')
(O/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
