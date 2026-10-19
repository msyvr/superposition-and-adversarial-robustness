from pathlib import Path
import itertools,json,hashlib,time,shutil
import numpy as np
from scipy.special import ndtr,softmax
from scipy.optimize import minimize,minimize_scalar,brentq
from scipy.optimize._numdiff import approx_derivative
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=Path(__file__).resolve().parent
B=np.array(list(itertools.product([0.,1.],repeat=5))); K=B.sum(1)
P=np.array([.1,.2,.35,.5,.65,.8]); S=np.r_[0.,np.arange(1,61)*.025]
TRAIN=.02
def weights(p):return p**K*(1-p)**(5-K)
def decode(x):
    theta=x[:5];r=np.sqrt(2*softmax(x[5:10]))
    V=np.array([np.cos(theta),np.sin(theta)])
    return V*r,V,x[10:]
def objective(x,p):
    theta=x[:5];u=softmax(x[5:10]);r=np.sqrt(2*u)
    diff=theta[:,None]-theta[None,:];C=np.cos(diff);sn=np.sin(diff)
    br=B*r;mu=br@C;t=x[10:];sign=2*B-1;z=-sign*(mu-t)/TRAIN
    prob=weights(p);rr=prob@ndtr(z);use=rr<min(p,1-p)
    loss=np.minimum(rr,min(p,1-p)).sum()
    d=-prob[:,None]*sign*np.exp(-z*z/2)/np.sqrt(2*np.pi)/TRAIN*use
    ga=[];gl=[]
    for l in range(5):
        dm=-br[:,l,None]*sn[l,:];dm[:,l]+=br@sn[:,l]
        ga.append(np.sum(d*dm))
        dl=.5*(br[:,l,None]*C[l,:]-u[l]*mu)
        gl.append(np.sum(d*dl))
    return float(loss),np.r_[ga,gl,-d.sum(0)]
def detector_risks(W,V,t,p,s):
    mu=B@W.T@V
    if s==0:e=((mu>t)!=B)
    else:e=ndtr(-(2*B-1)*(mu-t)/(s*np.linalg.norm(V,axis=0)))
    return weights(p)@e
def risk(model,p,s):
    W,V,t,modes=model
    # Constant heads may have zero norm; replace them for intermediate arithmetic.
    vv=V.copy();vv[:,modes!=2]=np.array([[1.],[0.]])
    rr=detector_risks(W,vv,t,p,s)
    return float(np.where(modes==2,rr,np.where(modes==0,p,1-p)).sum())
def calibrate(W,V,t,p):
    means=B@W.T@V;prob=weights(p);new=t.copy();modes=np.full(5,2)
    for i in range(5):
        mu=means[:,i];sign=2*B[:,i]-1
        def f(th):return float(prob@ndtr(-sign*(mu-th)/TRAIN))
        def deriv(th):return float(prob@(sign*np.exp(-.5*((mu-th)/TRAIN)**2)/np.sqrt(2*np.pi)/TRAIN))
        grid=np.unique(np.r_[np.linspace(mu.min()-10*TRAIN,mu.max()+10*TRAIN,1501),(mu[:,None]+TRAIN*np.linspace(-10,10,41)).ravel(),t[i]])
        vals=np.array([deriv(q) for q in grid]);candidates=[t[i],grid[0],grid[-1]]
        for j in np.flatnonzero(vals[:-1]*vals[1:]<0):candidates.append(brentq(deriv,grid[j],grid[j+1],xtol=1e-14))
        candidates.extend(grid[vals==0]);rr=np.array([f(q) for q in candidates]);k=int(rr.argmin())
        if rr[k]<min(p,1-p):new[i]=candidates[k]
        else:modes[i]=0 if p<=.5 else 1
    return new,modes
def mono(p):
    def scalar(e):
        if e<=1e-15:return min(p,1-p)
        a=np.sqrt(e);t=a/2+TRAIN**2/a*np.log((1-p)/p)
        return p*ndtr((t-a)/TRAIN)+(1-p)*ndtr(-t/TRAIN)
    def f(e):return scalar(e)+scalar(2-e)+3*min(p,1-p)
    grid=np.linspace(0,2,201);values=np.array([f(e) for e in grid]);candidates=[0.,1.,2.]
    # Flat minima need no repeated refinement: include the best grid allocation.
    candidates.append(float(grid[values.argmin()]))
    for j in range(1,200):
        if values[j]<values[j-1] and values[j]<=values[j+1]:
            candidates.append(minimize_scalar(f,bounds=(grid[j-1],grid[j+1]),method='bounded').x)
    e=min(candidates,key=f);W=np.zeros((2,5));V=np.zeros((2,5));t=np.zeros(5)
    modes=np.full(5,0 if p<=.5 else 1)
    for i,energy in enumerate([e,2-e]):
        if energy>1e-15:
            a=np.sqrt(energy);W[i,i]=a;V[i,i]=1;t[i]=a/2+TRAIN**2/a*np.log((1-p)/p);modes[i]=2
    return (W,V,t,modes),dict(energy_first=float(e),training_risk=f(e))
def save_model(path,model,**kw):np.savez_compressed(path,W=model[0],V=model[1],thresholds=model[2],modes=model[3],**kw)
def predict(model,b,z,s):
    W,V,t,mo=model;ans=(b@W.T+s*z)@V>t;ans[:,mo==0]=False;ans[:,mo==1]=True
    return (ans!=b).sum(1)
def main():
    O=H/'run_v1';O.mkdir(exist_ok=False)
    shutil.copy(__file__,O/'run_snapshot.py');shutil.copy(H/'PROTOCOL.md',O/'PROTOCOL.md')
    x=np.r_[np.linspace(0,5,5),np.linspace(-.3,.3,5),np.full(5,.22)]
    check=float(abs(objective(x,.2)[1]-approx_derivative(lambda a:objective(a,.2)[0],x).ravel()).max())
    (O/'gradient_check.json').write_text(json.dumps(dict(max_error=check)))
    assert check<1e-5,check
    models=[];monos=[];rows=[]
    bounds=[(None,None)]*5+[(-12,12)]*5+[(-4,4)]*5
    for j,p in enumerate(P):
        mm,mr=mono(p);monos.append(mm);save_model(O/f'mono_p{p:.2f}.npz',mm)
        for k,seed in enumerate([None,20261060,20261061]):
            theta=2*np.pi*np.arange(5)/5 if seed is None else np.random.default_rng(seed).uniform(-np.pi,np.pi,5)
            x0=np.r_[theta,np.zeros(5),np.full(5,np.sqrt(.4)/2+TRAIN**2/np.sqrt(.4)*np.log((1-p)/p))]
            trace=[]
            result=minimize(lambda x:objective(x,p),x0,jac=True,method='L-BFGS-B',bounds=bounds,callback=lambda x:trace.append(objective(x,p)[0]),options=dict(maxiter=1500,maxls=50,ftol=1e-12,gtol=1e-7))
            W,V,t=decode(result.x);new,modes=calibrate(W,V,t,p);model=(W,V,new,modes)
            g=result.jac.copy()
            for q,(lo,hi) in enumerate(bounds):
                if lo is not None and result.x[q]<=lo+1e-8 and g[q]>0:g[q]=0
                if hi is not None and result.x[q]>=hi-1e-8 and g[q]<0:g[q]=0
            name=f'p{p:.2f}_start{k}';save_model(O/f'{name}.npz',model,initial_parameters=x0,parameters=result.x,joint_thresholds=t,gradient=result.jac,trace=trace)
            row=dict(name=name,p=float(p),start=k,seed=seed,success=bool(result.success),message=str(result.message),iterations=int(result.nit),projected_gradient=float(abs(g).max()),settled=bool(result.success and abs(g).max()<=1e-5),joint_training_risk=float(result.fun),calibrated_training_risk=risk(model,p,TRAIN),calibration_gain=float(result.fun)-risk(model,p,TRAIN),mono=mr,detected_concepts=int((modes==2).sum()),modes=modes.tolist(),energy=float((W*W).sum()),column_energies=(W*W).sum(0).tolist())
            models.append(model);rows.append(row);print(json.dumps(row),flush=True)
    exact=np.array([[risk(model,row['p'],s)-risk(monos[i//3],row['p'],s) for s in S] for i,(model,row) in enumerate(zip(models,rows))])
    for row,curve in zip(rows,exact):
        crossings=np.flatnonzero((curve[:-1]<0)&(curve[1:]>=0))
        row.update(clean_gap=float(curve[0]),maximum_noisy_gap=float(curve[1:].max()),meaningful_reversal=bool(curve[0]<-.01 and curve[1:].max()>.01),crossing_brackets=[[float(S[q]),float(S[q+1])] for q in crossings])
    np.savez_compressed(O/'prediction.npz',p=P,sigma=S,gaps=exact)
    (O/'prediction.json').write_text(json.dumps(rows,indent=2))
    frozen={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.npz')}
    (O/'frozen.json').write_text(json.dumps(dict(time_ns=time.time_ns(),hashes=frozen),indent=2))
    mc=exact.copy();se=exact.copy()
    for j,p in enumerate(P):
        rng=np.random.default_rng(20261062+j);b=(rng.random((20000,5))<p).astype(float);z=rng.normal(size=(20000,2))
        np.savez_compressed(O/f'test_draws_p{p:.2f}.npz',bits=b,noise=z)
        for l,s in enumerate(S):
            ref=predict(monos[j],b,z,s)
            for k in range(3):
                i=3*j+k;diff=predict(models[i],b,z,s)-ref;mc[i,l]=diff.mean();se[i,l]=diff.std(ddof=1)/np.sqrt(len(b))
        print('test completed p',p,flush=True)
    for i,row in enumerate(rows):
        row['pointwise_3se_reversal']=bool(mc[i,0]+3*se[i,0]<0 and np.any(mc[i,1:]-3*se[i,1:]>0))
        row['max_mc_discrepancy']=float(abs(mc[i]-exact[i]).max())
    np.savez_compressed(O/'evaluation.npz',p=P,sigma=S,theory=exact,simulation=mc,standard_error=se)
    (O/'results.json').write_text(json.dumps(rows,indent=2))
    fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for j,ax in enumerate(axs.flat):
        for k in range(3):
            i=3*j+k;ax.plot(S,exact[i],label=f'start {k}');ax.scatter(S[::4],mc[i,::4],s=10)
        ax.axhline(0,color='black',lw=.7);ax.set(title=f'trained/evaluated p={P[j]:.2f}',xlabel='Test code noise sigma',ylabel='Learned minus mono errors');ax.legend(fontsize=7)
    fig.suptitle('Frozen learned codes and calibrated detectors; lines exact, dots held-out simulation')
    fig.savefig(O/'risk_curves.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
    for k,ax in enumerate(axs):
        z=mc[k::3].T;im=ax.pcolormesh(P,S[1:],z[1:],cmap='RdBu_r',vmin=-.8,vmax=.8,shading='nearest')
        if exact[k::3,1:].min()<0<exact[k::3,1:].max():ax.contour(P,S[1:],exact[k::3,1:].T,levels=[0],colors='black')
        ax.set(title=f'Initialization {k}',xlabel='Training and test frequency p',ylabel='Test code noise sigma')
    fig.colorbar(im,ax=axs,label='Simulated learned minus mono errors')
    fig.suptitle('Six trained frequencies only; contours interpolate between these frequencies')
    fig.savefig(O/'learned_boundary.png',dpi=160);plt.close(fig)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
