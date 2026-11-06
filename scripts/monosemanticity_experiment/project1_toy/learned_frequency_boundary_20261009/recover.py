from pathlib import Path
import json,hashlib,time,shutil
import numpy as np
from scipy.special import ndtr,softmax
from scipy.optimize import minimize
import run as base
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;B=base.B;P=base.P;S=base.S;TRAIN=base.TRAIN
def objective(x,p):
    theta=x[:5];u=softmax(x[5:10]);r=np.sqrt(2*u)
    diff=theta[:,None]-theta[None,:];C=np.cos(diff);sn=np.sin(diff)
    br=B*r;mu=br@C;sign=2*B-1;z=-sign*(mu-x[10:])/TRAIN;prob=base.weights(p)
    loss=(prob@ndtr(z)).sum()
    d=-prob[:,None]*sign*np.exp(-z*z/2)/np.sqrt(2*np.pi)/TRAIN
    ga=[];gl=[]
    for l in range(5):
        dm=-br[:,l,None]*sn[l,:];dm[:,l]+=br@sn[:,l]
        ga.append(np.sum(d*dm));gl.append(np.sum(d*.5*(br[:,l,None]*C[l,:]-u[l]*mu)))
    return float(loss),np.r_[ga,gl,-d.sum(0)]
def finite_calibrate(x,p):
    W,V,t=base.decode(x);new,modes=base.calibrate(W,V,t,p)
    mu=B@W.T@V
    # Represent a calibration-selected constant by an extreme finite threshold
    # during joint optimization, rather than clipping its geometry gradient.
    new[modes==0]=np.maximum(new[modes==0],mu[:,modes==0].max(0)+10*TRAIN)
    new[modes==1]=np.minimum(new[modes==1],mu[:,modes==1].min(0)-10*TRAIN)
    out=x.copy();out[10:]=np.clip(new,-4,4)
    return out
def projected(x,g):
    gg=g.copy()
    for i in range(5,15):
        lo,hi=(-12,12) if i<10 else (-4,4)
        if x[i]<=lo+1e-8 and gg[i]>0:gg[i]=0
        if x[i]>=hi-1e-8 and gg[i]<0:gg[i]=0
    return float(abs(gg).max())
def main():
    O=H/'recovery_v2';O.mkdir(exist_ok=False)
    shutil.copy(__file__,O/'recover_snapshot.py');shutil.copy(H/'RECOVERY_PROTOCOL.md',O/'PROTOCOL.md')
    models=[];monos=[];rows=[]
    bounds=[(None,None)]*5+[(-12,12)]*5+[(-4,4)]*5
    for j,p in enumerate(P):
        mm,mr=base.mono(p);monos.append(mm);base.save_model(O/f'mono_p{p:.2f}.npz',mm)
        for k in range(3):
            name=f'p{p:.2f}_start{k}';initial=np.load(H/f'run_v1/{name}.npz')['initial_parameters'];x=finite_calibrate(initial,p);traces=[];stages=[]
            for round_id in range(8):
                before=objective(x,p)[0]
                opt=minimize(lambda q:objective(q,p),x,jac=True,method='L-BFGS-B',bounds=bounds,callback=lambda q:traces.append(objective(q,p)[0]),options=dict(maxiter=1500,maxls=50,ftol=1e-12,gtol=1e-7))
                accepted=opt.fun<=before+1e-10
                if accepted:x=opt.x.copy()
                pre=objective(x,p)[0];candidate=finite_calibrate(x,p);post=objective(candidate,p)[0]
                if post<=pre+1e-10:x=candidate
                loss,grad=objective(x,p);pg=projected(x,grad);gain=max(0,pre-loss)
                stages.append(dict(round=round_id,success=bool(opt.success),message=str(opt.message),iterations=int(opt.nit),accepted=bool(accepted),risk=float(loss),calibration_gain=float(gain),final_gradient=pg))
                if pg<=1e-5 and gain<=1e-8:break
            W,V,t=base.decode(x);modes=np.where(base.detector_risks(W,V,t,p,TRAIN)<=min(p,1-p),2,0 if p<=.5 else 1)
            model=(W,V,t,modes);base.save_model(O/f'{name}.npz',model,initial_parameters=initial,parameters=x,gradient=grad,trace=traces)
            row=dict(name=name,p=float(p),start=k,rounds=len(stages),stages=stages,settled=bool(pg<=1e-5 and gain<=1e-8),final_gradient=pg,training_risk=base.risk(model,p,TRAIN),finite_training_risk=loss,detected_concepts=int((modes==2).sum()),mono=mr)
            rows.append(row);models.append(model);print(json.dumps(row),flush=True)
    exact=np.array([[base.risk(model,r['p'],s)-base.risk(monos[i//3],r['p'],s) for s in S] for i,(model,r) in enumerate(zip(models,rows))])
    for row,curve in zip(rows,exact):
        crossing=np.flatnonzero((curve[:-1]<0)&(curve[1:]>=0))
        row.update(clean_gap=float(curve[0]),maximum_noisy_gap=float(curve[1:].max()),meaningful_reversal=bool(curve[0]<-.01 and curve[1:].max()>.01),crossing_brackets=[[float(S[q]),float(S[q+1])] for q in crossing])
    np.savez_compressed(O/'prediction.npz',p=P,sigma=S,gaps=exact)
    (O/'prediction.json').write_text(json.dumps(rows,indent=2))
    hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.glob('*.npz')}
    (O/'frozen.json').write_text(json.dumps(dict(time_ns=time.time_ns(),hashes=hashes),indent=2))
    mc=exact.copy();se=exact.copy()
    for j,p in enumerate(P):
        rng=np.random.default_rng(20261072+j);b=(rng.random((20000,5))<p).astype(float);z=rng.normal(size=(20000,2));np.savez_compressed(O/f'test_draws_p{p:.2f}.npz',bits=b,noise=z)
        for l,s in enumerate(S):
            ref=base.predict(monos[j],b,z,s)
            for k in range(3):
                i=3*j+k;diff=base.predict(models[i],b,z,s)-ref;mc[i,l]=diff.mean();se[i,l]=diff.std(ddof=1)/np.sqrt(len(b))
        print('fresh test p',p,flush=True)
    np.savez_compressed(O/'evaluation.npz',p=P,sigma=S,theory=exact,simulation=mc,standard_error=se)
    (O/'results.json').write_text(json.dumps(rows,indent=2))
    fig,axs=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for j,ax in enumerate(axs.flat):
        for k in range(3):
            i=3*j+k;ax.plot(S[1:],exact[i,1:],label=f'start{k}, settled={rows[i]["settled"]}');ax.scatter(S[1::4],mc[i,1::4],s=10)
        ax.axhline(0,color='black',lw=.7);ax.set(title=f'trained/evaluated p={P[j]:.2f}',xlabel='Test code noise sigma',ylabel='Learned minus mono errors');ax.legend(fontsize=6)
    fig.suptitle('Recovery: positive-noise risks after alternating geometry and calibration')
    fig.savefig(O/'risk_curves.png',dpi=160);plt.close(fig)
    fig,axs=plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
    for k,ax in enumerate(axs):
        im=ax.pcolormesh(P,S[1:],mc[k::3,1:].T,cmap='RdBu_r',vmin=-.8,vmax=.8,shading='nearest')
        if exact[k::3,1:].min()<0<exact[k::3,1:].max():ax.contour(P,S[1:],exact[k::3,1:].T,levels=[0],colors='black')
        ax.set(title=f'Initialization{k}',xlabel='Training and test frequency p',ylabel='Test code noise sigma')
    fig.colorbar(im,ax=axs,label='Simulated learned minus mono errors');fig.suptitle('Recovery: six trained frequencies; interpolated contours, no global-optimum claim')
    fig.savefig(O/'learned_boundary.png',dpi=160);plt.close(fig)
    print('COMPLETE',flush=True)
if __name__=='__main__':main()
