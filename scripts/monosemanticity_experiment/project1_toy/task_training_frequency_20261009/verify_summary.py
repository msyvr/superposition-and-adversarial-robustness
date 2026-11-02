"""Independent root, decision and conditional interval checks (no training)."""
from pathlib import Path
import itertools,json
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq
O=Path(__file__).resolve().parent/'run_v1';d=np.load(O/'test_results.npz');z=np.load(O/'prediction.npz');r=json.loads((O/'results.json').read_text())
B=np.array(list(itertools.product([0.,1.],repeat=5)));S=d['sigma'];checks=[]
def risk(c,sp,s,w):
    a=c@sp['V']-sp['thresholds'];n=np.linalg.norm(sp['V'],axis=0);n[n==0]=1
    e=((a>0)!=B[None,:,:]).astype(float) if s==0 else ndtr(-(2*B[None,:,:]-1)*a/(s*n))
    e[...,sp['modes']==0]=B[None,:,sp['modes']==0]
    return float(e.sum(-1).mean(0)@w)
for j,p in enumerate(d['p_train']):
    w=p**B.sum(1)*(1-p)**(5-B.sum(1));tag=f'p{p:.2f}';sp={n:dict(np.load(O/f'{tag}_{n}_spec.npz')) for n in ['shared','mono']}
    out=r['outcomes'][j];curve=d['simulation_gap'][j];ix=np.flatnonzero((curve[:-1]<0)&(curve[1:]>=0))[0];bb=S[ix:ix+2]
    assert np.array_equal(bb,out['observed_bracket'])
    clean=[]
    for n in sp:clean.append(risk(np.load(O/f'{tag}_{n}_test_codes.npz')['codes'],sp[n],0,w))
    assert abs(clean[0]-out['clean_shared'])<1e-14 and abs(clean[1]-out['clean_mono'])<1e-14
    for label,array,key in [('calibration',z['calibration_gap'][j],'calibration'),('affine',z['affine_gap'][j],'affine')]:
        cs={n:np.load(O/f'{tag}_{n}_development_codes.npz')['calibration'] if label=='calibration' else np.load(O/f'{tag}_{n}_affine.npz')['codes'] for n in sp}
        k=np.flatnonzero((array[:-1]<0)&(array[1:]>=0))[0]
        root=brentq(lambda s:risk(cs['shared'],sp['shared'],s,w)-risk(cs['mono'],sp['mono'],s,w),S[k],S[k+1])
        a=out[key];err=abs(root-bb.mean());ce=float(abs(curve-array).max())
        assert abs(root-a['predicted_root'])<1e-12 and abs(err-a['root_error'])<1e-12
        assert bool(clean[0]<clean[1] and err<=.025)==a['crossing_pass']
        assert (ce<=.03)==a['curve_pass'] and abs(ce-a['max_curve_error'])<1e-14
    boot=d['bootstrap'][:,j];valid=np.isfinite(boot);assert valid.sum()==out['bootstrap_resolved']
    assert np.allclose(np.quantile(boot[valid],[.025,.975]),out['bootstrap_interval'],atol=1e-14,rtol=0)
    checks.append(dict(p=float(p),roots_and_decisions_verified=True))
(O/'summary_verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
