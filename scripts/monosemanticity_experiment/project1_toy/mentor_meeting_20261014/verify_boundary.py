"""Separate state-loop/covariance audit; never imports the analysis runner."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,itertools,hashlib
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
H=Path(__file__).resolve().parent;O=H/'boundary_v1';OLD=H.parent/'task_training_frequency_20261009/run_v1'
B=np.array(list(itertools.product([0.,1.],repeat=5)));r=json.loads((O/'results.json').read_text());noise=np.load(OLD/'test_noise.npz')['noise']
assert all(hashlib.sha256((OLD/n).read_bytes()).hexdigest()==h for n,h in json.loads((O/'source_hashes.json').read_text()).items())
def risk(c,sp,p,s):
    score=np.einsum('bsi,ij->bsj',c,sp['V']);total=0.
    for k,b in enumerate(B):
        prob=float(np.prod(np.where(b,p,1-p)))
        for i in range(5):
            if sp['modes'][i]==0:total+=prob*b[i];continue
            if s==0:errs=((score[:,k,i]>sp['thresholds'][i])!=b[i]).astype(float)
            else:
                z=(sp['thresholds'][i]-score[:,k,i])/(s*np.linalg.norm(sp['V'][:,i]));errs=ndtr(z) if b[i] else ndtr(-z)
            total+=prob*errs.mean()
    return total
reports=[]
for row in r['comparisons']:
    p=row['p_train'];tag=f'p{p:.2f}';w=np.array([np.prod(np.where(b,p,1-p)) for b in B]);codes={};specs={}
    for name in ['shared','mono']:
        sp=dict(np.load(OLD/f'{tag}_{name}_spec.npz'));dev=np.load(OLD/f'{tag}_{name}_development_codes.npz');geo=np.load(O/f'{tag}_{name}_geometry.npz');mu=(dev['train'].mean(0)*w[:,None]).sum(0)
        A=np.column_stack([((dev['train'].mean(0)-mu)*(w*(B[:,i]-p))[:,None]).sum(0)/(p*(1-p)) for i in range(5)])
        assert np.max(abs(A-geo['A']))<1e-12
        sel=sp['modes']==2;scale=np.sqrt(2/(A*A).sum()) if row['convention'].startswith('equal_fitted') else np.sqrt(sel.sum()/(A[:,sel]**2).sum())
        assert abs(scale-row['scales'][name])<1e-12;codes[name]={k:dev[k]*scale for k in ['train','calibration']};codes[name]['test']=np.load(OLD/f'{tag}_{name}_test_codes.npz')['codes']*scale
        specs[name]={**sp,'thresholds':sp['thresholds']*scale}
        for split in codes[name]:
            oldcodes=dev[split] if split!='test' else np.load(OLD/f'{tag}_{name}_test_codes.npz')['codes'];assert np.array_equal(oldcodes@sp['V']>sp['thresholds'],codes[name][split]@sp['V']>specs[name]['thresholds'])
    a=np.load(O/f"{tag}_{row['convention']}.npz");S=a['sigma'];cal=[];test=[];mc=[]
    for s in S:
        cal.append(risk(codes['shared']['calibration'],specs['shared'],p,s)-risk(codes['mono']['calibration'],specs['mono'],p,s));test.append(risk(codes['shared']['test'],specs['shared'],p,s)-risk(codes['mono']['test'],specs['mono'],p,s))
        losses={}
        for name,sp in specs.items():
            noisy=codes[name]['test'][:,:,None,:]+s*noise;score=np.einsum('bsdi,ij->bsdj',noisy,sp['V']);decision=score>sp['thresholds'];decision[...,sp['modes']==0]=False;losses[name]=(decision!=B[None,:,None,:]).sum(-1).mean(2)
        mc.append(float(((losses['shared']-losses['mono'])@w).mean()))
    errs=[float(abs(np.array(cal)-a['calibration']).max()),float(abs(np.array(test)-a['test_conditional']).max()),float(abs(np.array(mc)-a['simulation']).max())];assert max(errs)<1e-12
    reports.append(dict(p=p,convention=row['convention'],max_calibration_test_and_mc_discrepancies=errs))
js=dict(status='verified',source_hashes=True,training_only_covariance_fit=True,scaling_preserves_clean_decisions=True,independent_probability_state_loop=True,comparisons=reports)
(O/'verification.json').write_text(json.dumps(js,indent=2));print(json.dumps(js,indent=2))
