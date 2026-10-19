"""Independent verification from stored arrays; does not import training runner."""
from pathlib import Path
import hashlib, itertools, json
import numpy as np
import torch
from scipy.special import ndtr
from scipy.optimize import brentq

H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'run_v1'
B=np.array(list(itertools.product([0.,1.],repeat=5)))
count=B.sum(1);weight=.2**count*.8**(5-count)
data=np.load(O/'test_results.npz');S=data['sigma'];P=data['p']
stateweights=P[None,:]**count[:,None]*(1-P[None,:])**(5-count[:,None])
specs={n:dict(np.load(O/f'{n}_spec.npz')) for n in ['shared','mono']}
test={n:np.load(O/f'{n}_test_codes.npz')['codes'] for n in specs}
cal={n:np.load(O/f'{n}_development_codes.npz')['calibration'] for n in specs}
noise=np.load(O/'test_noise.npz')['noise']

def err(codes,sp,s):
    scores=codes@sp['V'];norm=np.linalg.norm(sp['V'],axis=0);norm[norm==0]=1
    if s==0:e=((scores>sp['thresholds'])!=B[None,:,:]).astype(float)
    else:
        inactive=ndtr((scores-sp['thresholds'])/(s*norm))
        active=ndtr((sp['thresholds']-scores)/(s*norm))
        e=np.where(B[None,:,:]>0,active,inactive)
    e[...,sp['modes']==0]=B[None,:,sp['modes']==0]
    return e.sum(-1)

frozen=json.loads((O/'frozen_prediction_hashes.json').read_text())
hash_checks={n:hashlib.sha256((O/n).read_bytes()).hexdigest()==v for n,v in frozen['hashes'].items()}
assert all(hash_checks.values())
ids=np.load(O/'split_ids.npz')
assert not set(ids['train'])&set(ids['calibration'])
prior_checks=[]
for folder in ['visual_detection_boundary_20261008','visual_learned_boundaries_20261009']:
    previous=np.load(R/f'project1_toy/{folder}/run_v1/split_ids.npz')
    ok=not set(np.r_[ids['train'],ids['calibration']])&set(np.r_[previous['train'],previous['calibration']]) and not set(ids['test'])&set(previous['test'])
    assert ok;prior_checks.append(ok)
timing=frozen['time_ns']<(O/'test_images.npz').stat().st_mtime_ns
assert timing
histories={n:json.loads((O/f'{n}_history.json').read_text()) for n in specs}
assert all(len(h)==80 and all(x['completed'] for x in h) for h in histories.values())
replayed=[]
for s in S:
    errors={}
    for n,sp in specs.items():
        values=np.einsum('bsdi,ij->bsdj',test[n][:,:,None,:]+s*noise,sp['V'])
        detected=values>sp['thresholds'];detected[...,sp['modes']==0]=False
        errors[n]=(detected!=B[None,:,None,:]).sum(-1).mean(2)
    replayed.append(errors['shared']-errors['mono'])
replayed=np.array(replayed)
raw_error=float(abs(replayed-data['state_background_gap']).max());assert raw_error==0
heat=replayed.mean(1)@stateweights
heat_error=float(abs(heat-data['simulation_gap']).max());assert heat_error<1e-14
clean=(err(test['shared'],specs['shared'],0)-err(test['mono'],specs['mono'],0))@weight
assert np.max(abs(clean-data['clean_background_gap']))<1e-14
exact=np.array([(err(test['shared'],specs['shared'],s).mean(0)-err(test['mono'],specs['mono'],s).mean(0))@stateweights for s in S])
gaussian_error=float(abs(exact-data['test_conditional_gap']).max())
# Float32 sin/cos produces heads only approximately unit length. Independent
# formula retains their actual norm; runner assumes unit length as registered.
assert gaussian_error<2e-7
pred=json.loads((O/'prediction.json').read_text());stored=np.load(O/'prediction.npz')
torch.set_num_threads(4)
model_replay={}
images=np.load(O/'test_images.npz')['images']
for n,sp in specs.items():
    network=torch.nn.Sequential(torch.nn.Conv2d(3,8,5,2,2),torch.nn.ReLU(),
        torch.nn.Conv2d(8,16,3,2,1),torch.nn.ReLU(),torch.nn.Flatten(),
        torch.nn.Linear(1024,32),torch.nn.ReLU(),torch.nn.Linear(32,2))
    network.load_state_dict(torch.load(O/f'{n}_model.pt',weights_only=True));network.eval()
    with torch.inference_mode():
        raw=np.concatenate([network(torch.from_numpy(images[j:j+128])).numpy() for j in range(0,len(images),128)]).reshape(-1,32,2).astype(float)
    recovered=(raw-sp['mean'])*float(sp['scale'])
    model_replay[n]=float(abs(recovered-test[n]).max())
    assert model_replay[n]==0
cal_exact=np.array([(err(cal['shared'],specs['shared'],s).mean(0)-err(cal['mono'],specs['mono'],s).mean(0))@stateweights for s in S])
cal_error=float(abs(cal_exact-stored['calibration_gap']).max());assert cal_error<2e-7
def first_bracket(curve):
    found=np.flatnonzero((curve[:-1]<0)&(curve[1:]>=0))
    return S[found[0]:found[0]+2].tolist() if len(found) else None
result=json.loads((O/'results.json').read_text())
observed=replayed@weight;curve=observed.mean(1)
assert first_bracket(curve)==result['observed_bracket']
rng=np.random.default_rng(20261117);bootstrap=[]
for j in range(512):
    take=rng.integers(0,128,128)
    assert np.array_equal(take,data['bootstrap_indices'][j])
    bb=first_bracket(observed[:,take].mean(1));bootstrap.append(np.mean(bb) if bb else np.nan)
bootstrap=np.array(bootstrap)
assert np.array_equal(bootstrap,data['bootstrap'],equal_nan=True)
valid=np.isfinite(bootstrap)
assert valid.sum()==result['bootstrap_resolved']
if valid.sum()>=.95*512:assert np.allclose(np.quantile(bootstrap[valid],[.025,.975]),result['bootstrap_interval'],atol=1e-15,rtol=0)
energy={}
for n in specs:
    development=np.load(O/f'{n}_development_codes.npz')
    code=development['train']
    energy[n]=float((code**2).sum(-1).mean(0)@weight)
    assert abs(energy[n]-2)<1e-10
    assert np.max(abs((code.mean(0)*weight[:,None]).sum(0)))<1e-10
    design=np.c_[np.ones(32),B]
    fit=np.linalg.lstsq(design*np.sqrt(weight[:,None]),code.mean(0)*np.sqrt(weight[:,None]),rcond=None)[0]
    assert np.allclose(fit,pred['affine_fit'][n]['coefficients'],atol=1e-12,rtol=0)
report=dict(status='verified',all_frozen_hashes_match=True,prediction_before_test=timing,
            prior_background_disjointness=prior_checks,raw_replay_max_error=raw_error,
            heatmap_replay_max_error=heat_error,gaussian_actual_norm_max_difference=gaussian_error,
            calibration_actual_norm_max_difference=cal_error,
            maximum_shared_head_norm_deviation=float(abs(np.linalg.norm(specs['shared']['V'],axis=0)-1).max()),
            normalized_training_energy=energy,bootstrap_exact_replay=True,
            saved_model_to_test_code_max_error=model_replay,
            limitation='Float32 trigonometric heads are approximately unit; exact actual-norm Gaussian discrepancy recorded. One seed and semi-synthetic visual task; no causal monosemanticity proof.')
(O/'independent_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report,indent=2))
