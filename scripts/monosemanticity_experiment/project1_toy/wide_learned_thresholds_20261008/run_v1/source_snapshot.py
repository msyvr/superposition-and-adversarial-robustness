from pathlib import Path
import itertools,json,hashlib,time,shutil
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent; O=H/'run_v1';O.mkdir(exist_ok=False)
shutil.copyfile(__file__,O/'source_snapshot.py');shutil.copyfile(H/'PROTOCOL.md',O/'PROTOCOL.md')
torch.set_num_threads(2)
B=np.array(list(itertools.product([0.,1.],repeat=5)));K=B.sum(1);a=np.sqrt(.4);p0=.2;s0=.1
prob=p0**K*(1-p0)**(5-K);bt=torch.tensor(B,dtype=torch.float64);pt=torch.tensor(prob,dtype=torch.float64)
def risk(v,t,p,s):
 margin=(2*B-1)*(a*B@(v.T@v)-t)
 e=(((a*B@(v.T@v))>t)!=B) if s==0 else ndtr(-margin/s)
 return float(np.sum((p**K*(1-p)**(5-K))[:,None]*e))
def objective(x,m,orth=False):
 raw=torch.tensor(x,dtype=torch.float64,requires_grad=True)
 if orth:v=torch.eye(5,dtype=torch.float64);t=raw
 else:
  r=raw[:m*5].reshape(m,5);v=r/torch.linalg.vector_norm(r,dim=0);t=raw[m*5:]
 margin=(2*bt-1)*(a*bt@(v.T@v)-t)
 loss=(pt[:,None]*torch.special.ndtr(-margin/s0)).sum();loss.backward()
 return float(loss.detach()),raw.grad.detach().numpy()
opts=dict(maxiter=1000,ftol=1e-13,gtol=1e-9,maxls=50)
orth=minimize(lambda x:objective(x,5,True),np.full(5,a/2),jac=True,method='L-BFGS-B',options=opts)
tstar=a/2+(s0*s0/a)*np.log((1-p0)/p0);bound=risk(np.eye(5),np.full(5,tstar),p0,s0)
baseline=dict(thresholds=orth.x.tolist(),analytic_threshold=tstar,risk=risk(np.eye(5),orth.x,p0,s0),analytic_bound=bound,success=bool(orth.success),gradient_max=float(abs(orth.jac).max()))
np.savez_compressed(O/'orthogonal.npz',V=np.eye(5),thresholds=orth.x)
rows=[];models=[]
for m in [5,6]:
 for seed in [20261050,20261051,20261052]:
  v0=np.random.default_rng(seed).normal(size=(m,5));v0/=np.linalg.norm(v0,axis=0);trace=[]
  x0=np.r_[v0.ravel(),np.full(5,a/2)]
  opt=minimize(lambda x:objective(x,m),x0,jac=True,method='L-BFGS-B',callback=lambda x:trace.append(objective(x,m)[0]),options=opts)
  raw=opt.x[:m*5].reshape(m,5);v=raw/np.linalg.norm(raw,axis=0);t=opt.x[m*5:];grad=objective(np.r_[v.ravel(),t],m)[1]
  final=risk(v,t,p0,s0);row=dict(m=m,seed=seed,success=bool(opt.success),message=str(opt.message),iterations=int(opt.nit),initial_risk=risk(v0,np.full(5,a/2),p0,s0),risk=final,bound_gap=final-bound,clean_risk=risk(v,t,p0,0),max_abs_offdiagonal=float(abs(v.T@v-np.eye(5)).max()),thresholds=t.tolist(),max_threshold_error=float(abs(t-tstar).max()),gradient_max=float(abs(grad).max()),settled=bool(opt.success and abs(grad).max()<=1e-5),reaches_bound=bool(abs(final-bound)<=1e-8),rank=int(np.linalg.matrix_rank(v)),energy=float(np.sum((a*v)**2)))
  np.savez_compressed(O/f'm{m}_seed{seed}.npz',V=v,W=a*v,thresholds=t,initial_V=v0,initial_thresholds=x0[m*5:],trace=trace,parameters=opt.x,gradient=grad)
  rows.append(row);models.append(v);print(json.dumps(row),flush=True)
(O/'training_results.json').write_text(json.dumps(dict(baseline=baseline,runs=rows),indent=2))
hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.npz')};(O/'frozen_training.json').write_text(json.dumps(dict(time_ns=time.time_ns(),hashes=hashes),indent=2))
P=np.arange(2,33)*.025;S=np.arange(1,61)*.025;exact=np.zeros((6,len(S),len(P)));mc=exact.copy();se=exact.copy();rng=np.random.default_rng(20261053)
for j,p in enumerate(P):
 b=(rng.random((10000,5))<p).astype(float);z=rng.normal(size=(10000,6));np.savez_compressed(O/f'draws_{j:02d}.npz',bits=b,noise=z)
 for i,s in enumerate(S):
  ref=np.sum((a*b+s*z[:,:5]>orth.x)!=b,axis=1)
  for q,(row,v) in enumerate(zip(rows,models)):
   exact[q,i,j]=risk(v,np.array(row['thresholds']),p,s)-risk(np.eye(5),orth.x,p,s)
   score=(a*b@v.T+s*z[:,:row['m']])@v;d=np.sum((score>row['thresholds'])!=b,axis=1)-ref
   mc[q,i,j]=d.mean();se[q,i,j]=d.std(ddof=1)/np.sqrt(len(b))
for q,row in enumerate(rows):row['maximum_exact_frozen_gap']=float(abs(exact[q]).max());row['numerically_coincident']=bool(abs(exact[q]).max()<=1e-8)
np.savez_compressed(O/'grids.npz',p=P,sigma=S,theory=exact,simulation=mc,standard_error=se)
(O/'results.json').write_text(json.dumps(dict(baseline=baseline,runs=rows),indent=2))
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
for q,(row,v) in enumerate(zip(rows,models)):
 label=f"m{row['m']} seed{row['seed']}";axes[0].semilogy(np.arange(len(np.load(O/f"m{row['m']}_seed{row['seed']}.npz")['trace']))+1,np.load(O/f"m{row['m']}_seed{row['seed']}.npz")['trace'],label=label)
 axes[1].plot(S,exact[q,:,6],label=label)
axes[0].axhline(bound,color='black',ls='--',label='Analytic global bound');axes[0].set(xlabel='Local optimization iteration',ylabel='Expected concept errors',title='Joint geometry and threshold training');axes[0].legend(fontsize=7)
axes[1].axhline(0,color='gray');axes[1].set(xlabel='Evaluation code noise sigma',ylabel='Learned minus orthogonal risk',title='Frozen thresholds; evaluation p=.2')
fig.savefig(O/'training_and_risk.png',dpi=170)
fig,axes=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
for ax,row,v in zip(axes.flat,rows,models):
 im=ax.imshow(v.T@v-np.eye(5),cmap='RdBu_r',vmin=-.025,vmax=.025);ax.set(title=f"m{row['m']} seed{row['seed']}",xlabel='Concept',ylabel='Concept')
fig.colorbar(im,ax=axes,label='Gram minus orthogonal Gram (fixed scale)');fig.savefig(O/'learned_overlap.png',dpi=170)
print('Completed six runs and frozen evaluation.',flush=True)

