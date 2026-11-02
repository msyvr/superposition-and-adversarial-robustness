"""Independent saved-weight, loss, Gaussian, split and timing audit."""
from pathlib import Path
import itertools,json,hashlib
import numpy as np
import torch
from scipy.special import ndtr
H=Path(__file__).resolve().parent;O=H/'run_v1';R=H.parents[1]
B=np.array(list(itertools.product([0.,1.],repeat=5)));d=np.load(O/'test_results.npz');pred=np.load(O/'prediction.npz')
S=d['sigma'];F=d['p_train'];noise=np.load(O/'test_noise.npz')['noise'];images=np.load(O/'test_images.npz')['images']
frozen=json.loads((O/'frozen_prediction_hashes.json').read_text())
assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==v for n,v in frozen['hashes'].items())
assert frozen['time_ns']<(O/'test_images.npz').stat().st_mtime_ns
ids=np.load(O/'split_ids.npz');assert not set(ids['train'])&set(ids['calibration'])
for folder in ['visual_detection_boundary_20261008','visual_learned_boundaries_20261009','task_learned_visual_20261009']:
    old=np.load(R/f'project1_toy/{folder}/run_v1/split_ids.npz');assert not set(ids['test'])&set(old['test'])
torch.set_num_threads(4);checks=[]
def error(c,sp,s):
    margin=c@sp['V']-sp['thresholds'];norm=np.linalg.norm(sp['V'],axis=0);norm[norm==0]=1
    e=((margin>0)!=B[None,:,:]).astype(float) if s==0 else ndtr(-(2*B[None,:,:]-1)*margin/(s*norm))
    e[...,sp['modes']==0]=B[None,:,sp['modes']==0]
    return e.sum(-1)
for j,p in enumerate(F):
    w=p**B.sum(1)*(1-p)**(5-B.sum(1));sp={};codes={};cal={};aff={};energies={}
    for name in ['shared','mono']:
        t=f'p{p:.2f}_{name}';sp[name]=dict(np.load(O/f'{t}_spec.npz'));codes[name]=np.load(O/f'{t}_test_codes.npz')['codes']
        dev=np.load(O/f'{t}_development_codes.npz');cal[name]=dev['calibration'];aff[name]=np.load(O/f'{t}_affine.npz')['codes']
        energies[name]=float((dev['train']**2).sum(-1).mean(0)@w);assert abs(energies[name]-2)<1e-10
        assert abs((dev['train'].mean(0)*w[:,None]).sum(0)).max()<1e-10
        history=json.loads((O/f'{t}_history.json').read_text());assert len(history)==80 and all(x['completed'] for x in history)
        net=torch.nn.Sequential(torch.nn.Conv2d(3,8,5,2,2),torch.nn.ReLU(),torch.nn.Conv2d(8,16,3,2,1),torch.nn.ReLU(),torch.nn.Flatten(),torch.nn.Linear(1024,32),torch.nn.ReLU(),torch.nn.Linear(32,2))
        net.load_state_dict(torch.load(O/f'{t}_model.pt',weights_only=True));net.eval()
        with torch.inference_mode():raw=np.concatenate([net(torch.from_numpy(images[k:k+128])).numpy() for k in range(0,len(images),128)]).reshape(-1,32,2).astype(float)
        assert np.array_equal((raw-sp[name]['mean'])*float(sp[name]['scale']),codes[name])
    replay=[];exact=[];cp=[];ap=[]
    for s in S:
        errs={}
        for name in sp:
            detected=(codes[name][:,:,None,:]+s*noise)@sp[name]['V']>sp[name]['thresholds'];detected[...,sp[name]['modes']==0]=False
            errs[name]=(detected!=B[None,:,None,:]).sum(-1).mean(2)
        replay.append(errs['shared']-errs['mono'])
        for c,target in [(codes,exact),(cal,cp),(aff,ap)]:target.append(float((error(c['shared'],sp['shared'],s)-error(c['mono'],sp['mono'],s)).mean(0)@w))
    replay=np.array(replay);assert np.array_equal(replay,d['state_background_gap'][j])
    curve=(replay@w).mean(1);assert np.max(abs(curve-d['simulation_gap'][j]))<1e-14
    assert np.max(abs(np.array(exact)-d['test_conditional_gap'][j]))<1e-14
    assert np.max(abs(np.array(cp)-pred['calibration_gap'][j]))<1e-14
    assert np.max(abs(np.array(ap)-pred['affine_gap'][j]))<1e-14
    checks.append(dict(p=float(p),saved_weight_replay='exact',raw_loss_replay='exact',energies=energies))
rng=np.random.default_rng(20261123)
for k in range(512):
    take=rng.integers(0,128,128);assert np.array_equal(take,d['bootstrap_indices'][k])
    for j,p in enumerate(F):
        w=p**B.sum(1)*(1-p)**(5-B.sum(1));v=(d['state_background_gap'][j]@w)[:,take].mean(1);ix=np.flatnonzero((v[:-1]<0)&(v[1:]>=0));vroot=np.mean(S[ix[0]:ix[0]+2]) if len(ix) else np.nan
        assert vroot==d['bootstrap'][k,j] or np.isnan(vroot) and np.isnan(d['bootstrap'][k,j])
report=dict(hashes=True,prediction_before_test=True,split_checks=True,gaussian_and_prediction_replay=True,bootstrap_replay=True,models=checks)
(O/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
