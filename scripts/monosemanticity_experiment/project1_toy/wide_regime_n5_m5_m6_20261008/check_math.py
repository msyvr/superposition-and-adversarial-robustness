from pathlib import Path
import json,itertools
import numpy as np
from scipy.special import ndtr
H=Path(__file__).parent;a=np.load(H/'fixed_run/grids.npz');W=a['W_overlap'];amp=np.sqrt(.4);B=np.array(list(itertools.product([0.,1.],repeat=5)));k=B.sum(1);C=W.T@W/.4;means=B@C
margin=(2*B-1)*amp*(means-.5)
coeff=[int(((means>.5)!=B).sum(1)[k==j].sum()) for j in range(6)]
rows=[]
for p in [.2,.5,.8]:
 prob=p**k*(1-p)**(5-k);expected=(prob[:,None]*margin).sum()
 predicted=5*amp*(.5-.75*p*(2*p-1))
 assert abs(expected-predicted)<1e-12
 for s in [100,1000]:
  gap=float(prob@ndtr(-margin/s).sum(1)-5*ndtr(-amp/(2*s)))
  leading=5*amp*.75*p*(2*p-1)/(s*np.sqrt(2*np.pi))
  rows.append(dict(p=p,sigma=s,gap=gap,leading=leading,remainder=gap-leading))
ties=abs(B@a['W_pentagon_embedded'].T@(a['W_pentagon_embedded']/amp)-amp/2)<1e-12
stable=((B@a['W_pentagon_embedded'].T@(a['W_pentagon_embedded']/amp)-amp/2)>1e-12)!=B
report=dict(overlap_clean_error_polynomial_coefficients=coeff,gram_min_eigenvalue=float(np.linalg.eigvalsh(C).min()),gram_rowsums=C.sum(1).tolist(),high_noise_checks=rows,embedded_pentagon_clean_with_strict_ties_absent=float((.2**k*.8**(5-k))@stable.sum(1)),embedded_pentagon_threshold_ties=int(ties.sum()),limitation='High-noise expansion is asymptotic, not the finite crossing formula. Pentagon raw floating-point zero-noise score is not used as a mathematical result.')
(H/'MATH_CHECK.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
