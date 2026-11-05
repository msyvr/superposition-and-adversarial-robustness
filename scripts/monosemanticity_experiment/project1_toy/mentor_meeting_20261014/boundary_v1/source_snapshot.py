"""Post-hoc budget matching with train-only dictionaries and frozen detectors."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import itertools,json,hashlib,shutil
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;R=H.parents[1];OLD=H.parent/'task_training_frequency_20261009/run_v1';O=H/'boundary_v1'
B=np.array(list(itertools.product([0.,1.],repeat=5)))
def js(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf8')
def error(c,sp,s):
    score=c@sp['V']-sp['thresholds'];norm=np.linalg.norm(sp['V'],axis=0);norm[norm==0]=1
    e=((score>0)!=B[None,:,:]).astype(float) if s==0 else ndtr(-(2*B[None,:,:]-1)*score/(s*norm))
    e[...,sp['modes']==0]=B[None,:,sp['modes']==0]
    return e.sum(-1)
def risk(c,sp,w,s):return float(error(c,sp,s).mean(0)@w)
def roots(fun,S):
    grid=np.r_[0,S];vals=np.array([fun(s) for s in grid]);return [float(brentq(fun,a,b)) for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]) if fa<0<fb]
def main():
    O.mkdir(exist_ok=False);shutil.copy(__file__,O/'source_snapshot.py');shutil.copy(H/'PROTOCOL.md',O/'PROTOCOL.md')
    d=np.load(OLD/'test_results.npz');S=d['sigma'];noise=np.load(OLD/'test_noise.npz')['noise'];geometry=[];rows=[];fits={}
    for p in d['p_train']:
        w=p**B.sum(1)*(1-p)**(5-B.sum(1));tag=f'p{p:.2f}';fits[tag]={}
        for name in ['shared','mono']:
            t=f'{tag}_{name}';dev=np.load(OLD/f'{t}_development_codes.npz');sp=dict(np.load(OLD/f'{t}_spec.npz'));cs={k:dev[k] for k in ['train','calibration']};cs['test']=np.load(OLD/f'{t}_test_codes.npz')['codes']
            X=np.c_[np.ones(32),B];coef=np.linalg.lstsq(X*np.sqrt(w[:,None]),cs['train'].mean(0)*np.sqrt(w[:,None]),rcond=None)[0];A=coef[1:].T;bias=coef[0];pred=X@coef
            # Separate covariance calculation does not call least squares.
            average=(cs['train'].mean(0)*w[:,None]).sum(0);cov=((B-p)*w[:,None]).T@cs['train'].mean(0)/(p*(1-p));assert abs(cov.T-A).max()<1e-12
            norms=np.linalg.norm(A,axis=0);cos=A.T@A/np.maximum(norms[:,None]*norms[None,:],1e-30)
            residual={k:float((((c-pred[None,:,:])**2).sum(-1).mean(0)@w)/((c**2).sum(-1).mean(0)@w)) for k,c in cs.items()}
            active=np.flatnonzero(sp['modes']==2);outside=np.setdiff1d(np.arange(5),active)
            energy=float((A*A).sum());selected=float((A[:,active]**2).sum());others=float((A[:,outside]**2).sum())
            row=dict(p_train=float(p),model=name,column_norms=norms.tolist(),cosines=cos.tolist(),fitted_dictionary_energy=energy,readout_column_energy=selected,outside_readout_column_energy=others,
                residual_energy_fraction=residual,weighted_training_signal_energy=float((cs['train']**2).sum(-1).mean(0)@w))
            geometry.append(row);np.savez_compressed(O/f'{t}_geometry.npz',A=A,intercept=bias,cosines=cos,**{k:c for k,c in cs.items()})
            fits[tag][name]=(cs,sp,row)
        for convention in ['equal_fitted_dictionary_energy','equal_readout_concept_amplitude']:
            codes={};specs={};scales={}
            for name,(cs,sp,g) in fits[tag].items():
                scale=float(np.sqrt(2/g['fitted_dictionary_energy'])) if convention.startswith('equal_fitted') else float(np.sqrt(np.sum(sp['modes']==2)/g['readout_column_energy']))
                scales[name]=scale;codes[name]={k:c*scale for k,c in cs.items()};specs[name]={**sp,'thresholds':sp['thresholds']*scale}
                before=(cs['test']@sp['V']>sp['thresholds']);after=(codes[name]['test']@sp['V']>specs[name]['thresholds']);assert np.array_equal(before,after)
            a=np.sqrt(.4) if convention.startswith('equal_fitted') else 1.
            angle=np.arange(5)*2*np.pi/5;V=np.stack([np.cos(angle),np.sin(angle)]);Ws=a*V;Wm=np.c_[np.eye(2),np.zeros((2,3))]
            ideal={};isp={}
            for name,W,VV,threshold,mode in [('shared',Ws,V,np.full(5,a/2),np.full(5,2)),('mono',Wm,Wm,np.r_[.5,.5,0,0,0],np.r_[2,2,0,0,0])]:
                mean=W@np.full(5,p);ideal[name]=(B@W.T-mean)[None,:,:];isp[name]=dict(V=VV,thresholds=threshold-mean@VV,modes=mode)
            gap=lambda split,s:risk(codes['shared'][split],specs['shared'],w,s)-risk(codes['mono'][split],specs['mono'],w,s)
            igap=lambda s:risk(ideal['shared'],isp['shared'],w,s)-risk(ideal['mono'],isp['mono'],w,s)
            cal=np.array([gap('calibration',s) for s in S]);test=np.array([gap('test',s) for s in S]);theory=np.array([igap(s) for s in S]);mc=[]
            for s in S:
                ee={}
                for name,sp in specs.items():
                    dec=(codes[name]['test'][:,:,None,:]+s*noise)@sp['V']>sp['thresholds'];dec[...,sp['modes']==0]=False
                    ee[name]=(dec!=B[None,:,None,:]).sum(-1).mean(2)
                mc.append(float((ee['shared']-ee['mono']).mean(0)@w))
            mc=np.array(mc);ix=np.flatnonzero((mc[:-1]<0)&(mc[1:]>=0));bracket=S[ix[0]:ix[0]+2].tolist() if len(ix) else None
            cr=roots(lambda s:gap('calibration',s),S);tr=roots(lambda s:gap('test',s),S);ir=roots(igap,S)
            row=dict(p_train=float(p),convention=convention,scales=scales,calibration_roots=cr,test_conditional_roots=tr,ideal_roots=ir,observed_bracket=bracket,
                ideal_root_inside_observed_bin=bool(bracket and ir and bracket[0]<=ir[0]<=bracket[1]),ideal_midpoint_error=abs(ir[0]-np.mean(bracket)) if ir and bracket else None,
                original_point025_tolerance_met=bool(bracket and ir and abs(ir[0]-np.mean(bracket))<=.025),calibration_max_curve_error=float(abs(mc-cal).max()),clean_risk_gap=gap('test',0))
            rows.append(row);np.savez_compressed(O/f'{tag}_{convention}.npz',sigma=S,simulation=mc,calibration=cal,test_conditional=test,pentagon=theory)
    js(O/'results.json',dict(geometry=geometry,comparisons=rows,scope='Train-fitted dictionary matching is conditional on an approximate additive representation. Not the original preregistered CNN comparison.'))
    js(O/'source_hashes.json',{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in OLD.iterdir() if f.suffix in ['.npz','.json']})
    fig,axes=plt.subplots(2,3,figsize=(13,7.5),constrained_layout=True)
    for row,ax in zip(rows,np.array(axes).T.ravel()):
        a=np.load(O/f"p{row['p_train']:.2f}_{row['convention']}.npz");ax.plot(S,a['pentagon'],label='Fixed pentagon',color='orange');ax.plot(S,a['calibration'],label='CNN calibration',color='black');ax.scatter(S,a['simulation'],s=7,label='CNN held-out draws');ax.axhline(0,color='gray',lw=.7)
        short='Total fitted energy 2' if row['convention'].startswith('equal_fitted') else 'Readout-concept RMS amplitude 1'
        ax.set(title=f"p={row['p_train']:.2f}; {short}",xlabel='Rescaled code-noise sigma',ylabel='Shared minus mono errors');ax.legend(fontsize=7)
    fig.savefig(O/'budget_matched_boundaries.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
    for g,ax in zip(geometry,np.array(axes).T.ravel()):
        im=ax.imshow(g['cosines'],cmap='RdBu_r',vmin=-1,vmax=1);ax.set(title=f"p={g['p_train']:.2f}, {g['model']}",xlabel='Training-fitted concept',ylabel='Training-fitted concept')
    fig.colorbar(im,ax=axes,label='Cosine between fitted concept directions');fig.savefig(O/'fitted_geometry.png',dpi=160);plt.close(fig)
    print(json.dumps(dict(comparisons=rows,residuals=[dict(p=g['p_train'],model=g['model'],residual=g['residual_energy_fraction']) for g in geometry]),indent=2))
if __name__=='__main__':main()
