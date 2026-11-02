import itertools,json,hashlib,shutil,time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize,brentq
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'run_v1';O.mkdir(exist_ok=False)
shutil.copyfile(__file__,O/'source_snapshot.py');shutil.copyfile(H/'PROTOCOL.md',O/'PROTOCOL.md')
torch.set_num_threads(2)
B=np.array(list(itertools.product([0.,1.],repeat=5)));k=B.sum(1);prob=.2**k*.8**(5-k);a=np.sqrt(.4)
bt=torch.tensor(B,dtype=torch.float64);pt=torch.tensor(prob,dtype=torch.float64)
P=np.arange(2,33)*.025;S=np.arange(1,61)*.025;records=[];models=[]
def decode(x,m):
 t=x.reshape(m,5);return t/np.linalg.norm(t,axis=0)
def objective(x,m):
 t=torch.tensor(x.reshape(m,5),dtype=torch.float64,requires_grad=True);v=t/torch.linalg.vector_norm(t,dim=0)
 margins=(2*bt-1)*(a*bt@v.T@v-a/2)
 loss=(pt[:,None]*torch.special.ndtr(-margins/.1)).sum();loss.backward()
 return float(loss.detach()),t.grad.detach().numpy().ravel()
def risk(v,p,s):
 margin=(2*B-1)*(a*B@v.T@v-a/2)
 e=(((a*B@v.T@v)>a/2)!=B) if s==0 else ndtr(-margin/s)
 return float(p**k@((1-p)**(5-k)*e.sum(1)))
def mono(s):return 0. if s==0 else float(5*ndtr(-a/(2*s)))
for m in [5,6]:
 for seed in [20261050,20261051,20261052]:
  v0=np.random.default_rng(seed).normal(size=(m,5));v0/=np.linalg.norm(v0,axis=0);trace=[]
  opt=minimize(lambda x:objective(x,m),v0.ravel(),jac=True,method='L-BFGS-B',callback=lambda x:trace.append(objective(x,m)[0]),options=dict(maxiter=1000,ftol=1e-13,gtol=1e-9,maxls=50))
  v=decode(opt.x,m);vv=torch.tensor(v,dtype=torch.float64,requires_grad=True);loss=(pt[:,None]*torch.special.ndtr(-(2*bt-1)*(a*bt@vv.T@vv-a/2)/.1)).sum();loss.backward();g=vv.grad.detach().numpy();tg=g-v*(v*g).sum(0)
  gram=v.T@v;off=gram-np.eye(5);norm=np.linalg.norm(opt.x.reshape(m,5),axis=0)
  rec=dict(m=m,seed=seed,success=bool(opt.success),message=str(opt.message),iterations=int(opt.nit),initial_training_risk=risk(v0,.2,.1),final_training_risk=risk(v,.2,.1),mono_training_risk=mono(.1),clean_risk=risk(v,.2,0),rank=int(np.linalg.matrix_rank(v)),energy=float((a*v*a*v).sum()),max_abs_overlap=float(abs(off).max()),rms_offdiagonal=float(np.sqrt((off*off).sum()/20)),row_offdiagonal_sums=off.sum(1).tolist(),tangent_gradient_max=float(abs(tg).max()),settled=bool(opt.success and abs(tg).max()<=1e-5),parameter_column_norms=norm.tolist())
  np.savez_compressed(O/f'm{m}_seed{seed}.npz',initial_V=v0,V=v,W=a*v,trace=np.array(trace),tangent_gradient=tg,parameters=opt.x)
  records.append(rec);models.append((m,seed,v));print(json.dumps(rec),flush=True)
(O/'training_results.json').write_text(json.dumps(records,indent=2));frozen={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in O.glob('*.npz')};(O/'frozen_training.json').write_text(json.dumps(dict(time_ns=time.time_ns(),hashes=frozen),indent=2))
pr=P[None,:]**k[:,None]*(1-P[None,:])**(5-k[:,None]);theory=np.array([[(ndtr(-(2*B-1)*(a*B@v.T@v-a/2)/s).sum(1)@pr)-mono(s) for s in S] for _,_,v in models]);mc=np.zeros_like(theory);se=np.zeros_like(theory)
rng=np.random.default_rng(20261053)
for j,p in enumerate(P):
 b=(rng.random((10000,5))<p).astype(float);z=rng.normal(size=(10000,6));np.savez_compressed(O/f'draws_{j:02d}.npz',bits=b,noise=z)
 for i,s in enumerate(S):
  ref=((a*b+s*z[:,:5]>a/2)!=b).sum(1)
  for q,(m,seed,v) in enumerate(models):
   e=(((a*b@v.T+s*z[:,:m])@v>a/2)!=b).sum(1);d=e-ref;mc[q,i,j]=d.mean();se[q,i,j]=d.std(ddof=1)/np.sqrt(len(b))
for rec,(_,_,v) in zip(records,models):
 grid=np.r_[0,S];g=[risk(v,.2,s)-mono(s) for s in grid]
 rec['roots_p02']=[float(brentq(lambda s:risk(v,.2,s)-mono(s),l,h)) for l,h,x,y in zip(grid[:-1],grid[1:],g[:-1],g[1:]) if x*y<0]
np.savez_compressed(O/'grids.npz',p=P,sigma=S,theory=theory,simulation=mc,standard_error=se)
(O/'results.json').write_text(json.dumps(records,indent=2))
fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
for q,(ax,rec) in enumerate(zip(axes.flat,records)):
 im=ax.pcolormesh(P,S,mc[q],cmap='RdBu_r',vmin=-.05,vmax=.05,shading='auto')
 if theory[q].min()<0<theory[q].max():ax.contour(P,S,theory[q],levels=[0],colors='black',linewidths=1.5)
 ax.set(title=f"m={rec['m']}, seed={rec['seed']}",xlabel='Evaluation frequency p',ylabel='Gaussian code noise sigma')
fig.colorbar(im,ax=axes,label='Learned-code error minus orthogonal-code error');fig.savefig(O/'learned_heatmaps.png',dpi=160)
fig,axes=plt.subplots(2,3,figsize=(10,6),constrained_layout=True)
for ax,(m,seed,v) in zip(axes.flat,models):
 im=ax.imshow(v.T@v,vmin=-1,vmax=1,cmap='RdBu_r');ax.set(title=f'm={m}, seed={seed}',xlabel='Concept',ylabel='Concept')
fig.colorbar(im,ax=axes,label='Normalized concept-direction overlap');fig.savefig(O/'learned_grams.png',dpi=160)
print('Training and simulations complete.',flush=True)
