"""Independent output audit; does not import training/evaluation runner."""
from pathlib import Path
import hashlib,json,itertools
import numpy as np
from scipy.stats import norm
H=Path(__file__).resolve().parent;O=H/'run_v1';R=H.parents[1]
results=json.loads((O/'results.json').read_text());frozen=json.loads((O/'frozen_prediction_hashes.json').read_text())
for name,value in frozen['hashes'].items():assert hashlib.sha256((O/name).read_bytes()).hexdigest()==value,name
ids=np.load(O/'split_ids.npz');old=np.load(R/'project1_toy/visual_detection_boundary_20261008/run_v1/split_ids.npz')
assert len(set(ids['train'])&set(ids['calibration']))==0
assert len(set(np.r_[ids['train'],ids['calibration']])&set(np.r_[old['train'],old['calibration']]))==0
assert len(set(ids['test'])&set(old['test']))==0
assert len(set(ids['test']))==128
if results['status']!='complete':
    assert not (O/'test_results.npz').exists();js=dict(status='verified_training_failure',results=results)
else:
    names=['mono','sharing0','sharing1','sharing2'];specs={n:np.load(O/f'{n}_spec.npz') for n in names}
    B=np.array(list(itertools.product([0.,1.],repeat=5)));K=B.sum(1);prob=.2**K*.8**(5-K)
    a=np.load(O/'test_results.npz');S=a['sigma'];P=a['p'];pr=P[None,:]**K[:,None]*(1-P[None,:])**(5-K[:,None])
    prediction=np.load(O/'prediction.npz');noise=np.load(O/'test_noise.npz')['noise']
    code={split:{n:np.load(O/f'{n}_{"test_codes" if split=="test" else "calibration"}.npz')['codes'] for n in names} for split in ['test','calibration']}
    code['ideal']={n:(B@specs[n]['W'].T)[None,:,:] for n in names}
    assert frozen['time_ns']<(O/'test_images.npz').stat().st_mtime_ns
    assert all(frozen['time_ns']<(O/f'{n}_test_codes.npz').stat().st_mtime_ns for n in names)
    before=json.loads((O/'pretraining_prediction.json').read_text())
    assert all(before['time_ns']<(O/f'{n}_history.json').stat().st_mtime_ns for n in names)
    def conditional(c,sp,s):
        means=np.einsum('bsk,ki->bsi',c,sp['V']);e=np.empty_like(means)
        for i in range(5):
            mode=sp['modes'][i]
            if mode!=2:e[...,i]=(mode!=B[:,i])[None,:]
            elif s==0:e[...,i]=((means[...,i]>sp['thresholds'][i])!=B[:,i])
            else:
                scale=s*np.sqrt(np.dot(sp['V'][:,i],sp['V'][:,i]));z=(sp['thresholds'][i]-means[...,i])/scale
                e[...,i]=np.where(B[None,:,i],norm.cdf(z),norm.sf(z))
        return e.sum(-1)
    theory={split:np.zeros_like(a['test_exact_gap']) for split in code};raw=np.empty_like(a['state_background_gaps']);max_raw=0.
    for j,s in enumerate(S):
        errors={}
        for n in names:
            sp=specs[n];scores=np.einsum('bsdk,ki->bsdi',code['test'][n][:,:,None,:]+s*noise,sp['V'])
            det=scores>sp['thresholds'];det[...,sp['modes']==0]=False;det[...,sp['modes']==1]=True
            errors[n]=np.count_nonzero(det!=B[None,:,None,:],axis=-1).mean(-1)
        for k in range(3):raw[k,j]=errors[f'sharing{k}']-errors['mono']
        for split in code:
            ref=conditional(code[split]['mono'],specs['mono'],s).mean(0)
            for k in range(3):theory[split][k,j]=(conditional(code[split][f'sharing{k}'],specs[f'sharing{k}'],s).mean(0)-ref)@pr
    max_raw=float(abs(raw-a['state_background_gaps']).max());assert max_raw==0
    max_formula=max(float(abs(theory['test']-a['test_exact_gap']).max()),float(abs(theory['ideal']-prediction['ideal_gap']).max()),float(abs(theory['calibration']-prediction['calibration_gap']).max()));assert max_formula<1e-12
    np.testing.assert_allclose(raw.mean(2)@pr,a['simulation_gap'],atol=1e-12)
    clean=np.array([(conditional(code['test'][f'sharing{k}'],specs[f'sharing{k}'],0)-conditional(code['test']['mono'],specs['mono'],0))@prob for k in range(3)])
    clean_difference=float(abs(clean-a['clean_background_gap']).max())
    def first(y):
        j=np.flatnonzero((y[:-1]<0)&(y[1:]>=0));return S[j[0]:j[0]+2] if len(j) else None
    p2=raw@prob;means=p2.mean(2)
    for k,r in enumerate(results['outcomes']):
        bracket=first(means[k]);np.testing.assert_allclose(bracket,r['observed_bracket'])
        assert bool(clean[k].mean()<0 and abs(np.mean(bracket)-r['ideal_root'])<=.025)==r['passed']
    rng=np.random.default_rng(20261098);boot=[]
    for _ in range(512):
        take=rng.integers(0,128,128);values=p2[:,:,take].mean(2);br=[first(values[k]) for k in range(3)];boot.append([np.mean(z) if z is not None else np.nan for z in br])
    np.testing.assert_allclose(boot,a['bootstrap'],atol=0,equal_nan=True)
    for lo,hi in [(1,2),(2,0),(1,0)]:
        d=np.array(boot)[:,hi]-np.array(boot)[:,lo];v=np.isfinite(d);q=np.quantile(d[v],[.025,.975])
        np.testing.assert_allclose(q,results['pairwise_bootstrap'][f'{hi}_minus_{lo}']['interval'])
    histories={n:json.loads((O/f'{n}_history.json').read_text()) for n in names}
    assert all(len(h)==80 and all(x['completed'] for x in h) for h in histories.values())
    js=dict(status='verified',max_raw_loss_discrepancy=max_raw,max_formula_discrepancy=max_formula,max_clean_replay_discrepancy=clean_difference,frozen_hashes=True,ideal_prediction_precedes_training=True,calibration_prediction_precedes_test=True,new_backgrounds_disjoint_from_old=True,all_four_models_completed_80_epochs=True,bootstrap_recomputed=True,results=results,scope='Conditional on one CNN initialization, controlled synthetic marks and Gaussian bottleneck noise. No novelty or natural-semantic generalization claim.')
(O/'independent_verification.json').write_text(json.dumps(js,indent=2));print(json.dumps(js,indent=2))
