import itertools,json,hashlib
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'fixed_run';O.mkdir(exist_ok=False)
B=np.array(list(itertools.product([0.,1.],repeat=5)));k=B.sum(1);a=np.sqrt(.4)
v=np.array([np.cos(2*np.pi*np.arange(5)/5),np.sin(2*np.pi*np.arange(5)/5)])
C=.25*np.eye(5)+.75*v.T@v;e,u=np.linalg.eigh(C);over=(u*np.sqrt(e))@u.T
q,_=np.linalg.qr(np.random.default_rng(20261040).normal(size=(5,5)))
codes=dict(orthogonal=a*np.eye(5),overlap=a*over,pentagon_embedded=a*np.vstack([v,np.zeros((3,5))]),orthogonal_rotated=a*q)
P=np.arange(2,33)*.025;S=np.arange(1,61)*.025
def err(W,s):
 d=W/np.linalg.norm(W,axis=0);means=B@W.T@d;t=np.linalg.norm(W,axis=0)/2
 return (((means>t)!=B) if s==0 else ndtr(-(2*B-1)*(means-t)/s)).sum(1)
def risk(W,p,s):return float((p**k*(1-p)**(5-k))@err(W,s))
theory={n:np.array([[risk(w,p,s)-risk(codes['orthogonal'],p,s) for p in P] for s in S]) for n,w in codes.items()}
simulation={n:np.empty((len(S),len(P))) for n in codes};se={n:np.empty((len(S),len(P))) for n in codes}
rng=np.random.default_rng(20261041)
for j,p in enumerate(P):
 b=(rng.random((20000,5))<p).astype(float);z=rng.normal(size=(20000,6));np.savez_compressed(O/f'draws_{j:02d}.npz',bits=b,noise=z)
 for i,s in enumerate(S):
  ref=((b@codes['orthogonal'].T+s*z[:,:5])>a/2)!=b
  for n,w in codes.items():
   d=w/a;pred=(b@w.T+s*z[:,:5])@d>a/2;dif=(pred!=b).sum(1)-ref.sum(1)
   simulation[n][i,j]=dif.mean();se[n][i,j]=dif.std(ddof=1)/np.sqrt(len(b))
np.savez_compressed(O/'grids.npz',p=P,sigma=S,**{f'W_{n}':w for n,w in codes.items()},**{f'theory_{n}':x for n,x in theory.items()},**{f'simulation_{n}':x for n,x in simulation.items()},**{f'se_{n}':x for n,x in se.items()})
result={}
for n,w in codes.items():
 vals=[risk(w,.2,s)-risk(codes['orthogonal'],.2,s) for s in np.r_[0,S]];grid=np.r_[0,S]
 roots=[float(brentq(lambda s:risk(w,.2,s)-risk(codes['orthogonal'],.2,s),l,h)) for l,h,x,y in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]) if x*y<0 and n not in ['orthogonal','orthogonal_rotated']]
 result[n]=dict(rank=int(np.linalg.matrix_rank(w)),energy=float((w*w).sum()),clean_risk_p02=risk(w,.2,0),roots_p02=roots,gap_at_05=risk(w,.2,.5)-risk(codes['orthogonal'],.2,.5),max_mc_difference=float(abs(simulation[n]-theory[n]).max()),max_formula_gap=float(abs(theory[n]).max()))
fig,ax=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
for axis,n in zip(ax,['overlap','pentagon_embedded']):
 im=axis.pcolormesh(P,S,simulation[n],cmap='RdBu_r',vmin=-.5,vmax=.5,shading='auto')
 if theory[n].min()<0<theory[n].max():axis.contour(P,S,theory[n],levels=[0],colors='black',linewidths=2)
 axis.set(title=n.replace('_',' '),xlabel='Concept frequency p',ylabel='Gaussian code noise sigma')
fig.colorbar(im,ax=ax,label='Code risk minus all-concept mono risk');fig.savefig(O/'wide_heatmap.png',dpi=180)
(O/'results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
