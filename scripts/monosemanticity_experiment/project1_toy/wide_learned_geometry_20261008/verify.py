"""Independent replay: do not import or execute the training program."""
from pathlib import Path
import itertools,json,hashlib
import numpy as np
from scipy.special import ndtr,comb
from scipy.optimize import brentq
H=Path(__file__).resolve().parent; O=H/'run_v1'
rows=json.loads((O/'results.json').read_text()); frozen=json.loads((O/'frozen_training.json').read_text())
grid=np.load(O/'grids.npz'); states=np.array(list(itertools.product([0,1],repeat=5))); counts=states.sum(1); a=np.sqrt(.4)
models=[]; checks=[]; max_formula=0.; max_replay=0.; max_se_error=0.
for row in rows:
 name=f"m{row['m']}_seed{row['seed']}.npz"; f=O/name
 assert hashlib.sha256(f.read_bytes()).hexdigest()==frozen['hashes'][name]
 d=np.load(f); v=d['V']; w=d['W']; C=v.T@v
 assert np.max(abs(np.linalg.norm(v,axis=0)-1))<1e-12
 assert abs((w*w).sum()-2)<1e-12 and np.max(abs(w-a*v))<1e-12
 assert np.linalg.matrix_rank(v)==5
 probs=.2**counts*.8**(5-counts)
 margin=np.array([[(2*b[i]-1)*(sum(C[i,j]*a*b[j] for j in range(5))-a/2) for i in range(5)] for b in states])
 r=float(np.sum(probs[:,None]*ndtr(-margin/.1)))
 assert abs(r-row['final_training_risk'])<1e-12
 # Finite difference on normalized directions checks the tangent gradient.
 def obj(x):
  u=x/np.linalg.norm(x,axis=0); margins=(2*states-1)*(a*states@(u.T@u)-a/2)
  return float(np.sum(probs[:,None]*ndtr(-margins/.1)))
 fd=np.empty_like(v); step=1e-5
 for ij in np.ndindex(v.shape):
  h=np.zeros_like(v);h[ij]=step;fd[ij]=(obj(v+h)-obj(v-h))/(2*step)
 gradient_error=float(np.max(abs(fd-d['tangent_gradient'])))
 assert gradient_error<1e-7
 checks.append(dict(m=row['m'],seed=row['seed'],risk=r,gradient_error=gradient_error,
  min_gram_eigenvalue=float(np.linalg.eigvalsh(C).min()),mean_offdiagonal=float((C.sum()-5)/20)))
 models.append(v)
for j,p in enumerate(grid['p']):
 d=np.load(O/f'draws_{j:02d}.npz');b=d['bits'];z=d['noise']
 assert (O/f'draws_{j:02d}.npz').stat().st_mtime_ns>frozen['time_ns']
 probs=p**counts*(1-p)**(5-counts)
 for i,s in enumerate(grid['sigma']):
  ref=np.sum((a*b+s*z[:,:5]>a/2)!=b,axis=1)
  for q,v in enumerate(models):
   m=v.shape[0]; score=(a*b@v.T+s*z[:,:m])@v
   delta=np.sum((score>a/2)!=b,axis=1)-ref
   max_replay=max(max_replay,abs(delta.mean()-grid['simulation'][q,i,j]))
   max_se_error=max(max_se_error,abs(delta.std(ddof=1)/np.sqrt(len(b))-grid['standard_error'][q,i,j]))
   margin=(2*states-1)*(a*states@(v.T@v)-a/2)
   exact=float(np.sum(probs[:,None]*ndtr(-margin/s))-5*ndtr(-a/(2*s)))
   max_formula=max(max_formula,abs(exact-grid['theory'][q,i,j]))
# A scalar symmetric family explains, but does not prove global selection.
def symmetric_risk(c):
 k=np.arange(5);prob=comb(4,k)*.2**k*.8**(4-k)
 return float(5*np.sum(prob*(.2*ndtr(-a*(.5+c*k)/.1)+.8*ndtr(-a*(.5-c*k)/.1))))
def derivative(c):
 k=np.arange(5);prob=comb(4,k)*.2**k*.8**(4-k)
 phi=lambda x:np.exp(-x*x/2)/np.sqrt(2*np.pi)
 return float(5*a/.1*np.sum(prob*k*(.8*phi(a*(.5-c*k)/.1)-.2*phi(a*(.5+c*k)/.1))))
c=brentq(derivative,-.03,-.01,xtol=1e-14)
err=grid['simulation']-grid['theory']; se=grid['standard_error']; valid=se>0
out=dict(status='verified',max_formula_discrepancy=max_formula,max_raw_replay_discrepancy=max_replay,
 max_standard_error_discrepancy=max_se_error,checks=checks,symmetric_stationary_c=c,
 symmetric_stationary_risk=symmetric_risk(c),symmetric_derivative_at_orthogonal=derivative(0),
 fraction_cells_within_3se=float(np.mean(abs(err[valid])<=3*se[valid])),
 max_standardized_discrepancy=float(np.max(abs(err[valid])/se[valid])),
 caveat='Shared samples make cells dependent; stationary solutions are not certified global optima.')
assert max_formula<1e-12 and max_replay==0 and max_se_error==0
(O/'independent_verification.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
