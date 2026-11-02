"""Independent checks without importing the experiment runner."""
from pathlib import Path
import itertools,json,hashlib
import numpy as np
from scipy.special import ndtr
H=Path(__file__).resolve().parent;O=H/'run_v1'
r=json.loads((O/'results.json').read_text());frozen=json.loads((O/'frozen_training.json').read_text());g=np.load(O/'grids.npz')
B=np.array(list(itertools.product([0,1],repeat=5)));k=B.sum(1);a=np.sqrt(.4)
def independent_risk(v,t,p,s):
 C=v.T@v;result=0.
 for b,kk in zip(B,k):
  weight=p**kk*(1-p)**(5-kk)
  for i in range(5):
   signal=a*sum(C[i,j]*b[j] for j in range(5))
   error=(int(signal>t[i])!=b[i]) if s==0 else ndtr(-(2*b[i]-1)*(signal-t[i])/s)
   result+=weight*error
 return float(result)
mono=np.load(O/'orthogonal.npz');tm=mono['thresholds'];tstar=a/2+.01/a*np.log(4)
bound=5*(.2*ndtr((tstar-a)/.1)+.8*ndtr(-tstar/.1))
assert abs(bound-r['baseline']['analytic_bound'])<1e-14
assert np.max(abs(tm-tstar))<1e-7
models=[];checks=[]
for row in r['runs']:
 name=f"m{row['m']}_seed{row['seed']}.npz";path=O/name
 assert hashlib.sha256(path.read_bytes()).hexdigest()==frozen['hashes'][name]
 d=np.load(path);v=d['V'];t=d['thresholds'];models.append((v,t))
 assert abs(np.sum(d['W']**2)-2)<1e-12 and np.max(abs(np.linalg.norm(v,axis=0)-1))<1e-12
 risk=independent_risk(v,t,.2,.1);assert abs(risk-row['risk'])<1e-13
 def obj(x):
  vv=x[:v.size].reshape(v.shape);vv/=np.linalg.norm(vv,axis=0);tt=x[v.size:]
  margins=(2*B-1)*(a*B@(vv.T@vv)-tt)
  return float(np.sum((.2**k*.8**(5-k))[:,None]*ndtr(-margins/.1)))
 x=np.r_[v.ravel(),t];fd=[];step=1e-5
 for i in range(len(x)):
  e=np.zeros_like(x);e[i]=step;fd.append((obj(x+e)-obj(x-e))/(2*step))
 gradient_error=float(np.max(abs(np.array(fd)-d['gradient'])));assert gradient_error<1e-7
 checks.append(dict(m=row['m'],seed=row['seed'],risk=risk,gradient_error=gradient_error,bound_gap=risk-bound))
replay=0.;formula=0.;se_error=0.
for j,p in enumerate(g['p']):
 d=np.load(O/f'draws_{j:02d}.npz');b=d['bits'];z=d['noise'];assert (O/f'draws_{j:02d}.npz').stat().st_mtime_ns>frozen['time_ns']
 for i,s in enumerate(g['sigma']):
  ref=np.sum((a*b+s*z[:,:5]>tm)!=b,axis=1)
  # Independent analytic enumeration is performed at every grid cell.
  rm=independent_risk(np.eye(5),tm,p,s)
  for q,(v,t) in enumerate(models):
   delta=np.sum(((a*b@v.T+s*z[:,:v.shape[0]])@v>t)!=b,axis=1)-ref
   replay=max(replay,abs(delta.mean()-g['simulation'][q,i,j]))
   se_error=max(se_error,abs(delta.std(ddof=1)/np.sqrt(len(b))-g['standard_error'][q,i,j]))
   formula=max(formula,abs(independent_risk(v,t,p,s)-rm-g['theory'][q,i,j]))
assert replay==0 and se_error==0 and formula<1e-12
err=g['simulation']-g['theory'];valid=g['standard_error']>0
out=dict(status='verified',analytic_threshold=tstar,analytic_bound=bound,checks=checks,
 max_formula_discrepancy=formula,max_raw_replay_discrepancy=replay,max_se_discrepancy=se_error,
 max_exact_frozen_gap=float(np.max(abs(g['theory']))),fraction_within_3se=float(np.mean(abs(err[valid])<=3*g['standard_error'][valid])),
 caveat='Independent noise orientations can give nonzero paired Monte Carlo gaps even for orthogonal encoders. Cells share draws; no simultaneous confidence claim.')
(O/'independent_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
