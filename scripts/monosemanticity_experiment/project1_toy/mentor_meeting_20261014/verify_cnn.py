"""Independent saved-model inference and all-output risk replay for Track B."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import itertools,json,hashlib
import numpy as np
import torch
from scipy.special import ndtr
H=Path(__file__).resolve().parent;O=H/'cnn_replication_v1';OLD=H.parent/'task_training_frequency_20261009/run_v1'
B=np.array(list(itertools.product([0.,1.],repeat=5)));w=np.array([np.prod(np.where(b,.2,.8)) for b in B]);r=json.loads((O/'results.json').read_text());frozen=json.loads((O/'frozen_hashes.json').read_text())
assert all(hashlib.sha256((O/n).read_bytes()).hexdigest()==v for n,v in frozen['hashes'].items())
assert frozen['time_ns']<min(f.stat().st_mtime_ns for f in O.glob('*_test_codes.npz'))
torch.set_num_threads(4);T=np.load(OLD/'test_images.npz')['images'];noise=np.load(OLD/'test_noise.npz')['noise'];models={};sps={};checks=[]
def error(c,sp,s=0):
    a=np.einsum('bsi,ij->bsj',c,sp['V'])-sp['thresholds'];norm=np.linalg.norm(sp['V'],axis=0);norm[norm==0]=1
    e=((a>0)!=B[None,:,:]).astype(float) if s==0 else np.where(B[None,:,:]>0,ndtr(-a/(s*norm)),ndtr(a/(s*norm)))
    e[...,sp['modes']==0]=B[None,:,sp['modes']==0];return e.sum(-1)
for row in r['bottleneck']:
    seed=row['seed'];cs={};cal={};sp={}
    for name in ['shared','mono']:
        key=f's{seed}_{name}';sp[name]=dict(np.load(O/f'{key}_spec.npz'));sps[key]=sp[name];cs[name]=np.load(O/f'{key}_test_codes.npz')['codes'];cal[name]=np.load(O/f'{key}_development.npz')['calibration']
        net=torch.nn.Sequential(torch.nn.Conv2d(3,8,5,2,2),torch.nn.ReLU(),torch.nn.Conv2d(8,16,3,2,1),torch.nn.ReLU(),torch.nn.Flatten(),torch.nn.Linear(1024,32),torch.nn.ReLU(),torch.nn.Linear(32,2));net.load_state_dict(torch.load(O/f'{key}.pt',weights_only=True));net.eval();models[key]=net
        with torch.inference_mode():raw=net(torch.from_numpy(T[:128])).numpy().reshape(4,32,2).astype(float)
        replay=(raw-sp[name]['mean'])*float(sp[name]['scale']);assert np.array_equal(replay,cs[name][:4])
        train=np.load(O/f'{key}_development.npz')['train'];assert abs((train**2).sum(-1).mean(0)@w-2)<1e-10
        assert len(json.loads((O/f'{key}_history.json').read_text()))==80
    a=np.load(O/f's{seed}_code_noise.npz');mc=[];cp=[]
    for k,s in enumerate(a['sigma']):
        ee={}
        for name,ss in sp.items():
            score=np.einsum('bsdi,ij->bsdj',cs[name][:,:,None,:]+s*noise,ss['V']);dec=score>ss['thresholds'];dec[...,ss['modes']==0]=False;ee[name]=(dec!=B[None,:,None,:]).sum(-1).mean(2)
        gap=ee['shared']-ee['mono'];assert np.array_equal(gap,a['state_background_gap'][k]);mc.append(float(gap.mean(0)@w));cp.append(float((error(cal['shared'],sp['shared'],s)-error(cal['mono'],sp['mono'],s)).mean(0)@w))
    assert abs(np.array(mc)-a['simulation']).max()<1e-14 and abs(np.array(cp)-a['calibration']).max()<1e-14
    ix=np.flatnonzero((np.array(mc)[:-1]<0)&(np.array(mc)[1:]>=0))[0];assert np.array_equal(a['sigma'][ix:ix+2],row['observed_bracket'])
    checks.append(dict(seed=seed,raw_code_noise_replay='exact',calibration_replay=True,clean_saved_weight_replay='exact first128images'))
pixel=np.load(O/'pixel_results.npz');records=json.loads((O/'pixel_noise_records.json').read_text());replayed=np.zeros_like(pixel['background_gap']);inference=[];pixel_risks=[]
for j,sigma in enumerate(pixel['sigma']):
    losses={key:[] for key in models}
    for record in [x for x in records if x['level_index']==j]:
        rng=np.random.default_rng(record['seed']);inp=T if sigma==0 else np.clip(T+np.float32(sigma)*rng.standard_normal(T.shape,dtype=np.float32),0,1)
        assert hashlib.sha256(inp.tobytes()).hexdigest()==record['input_sha256']
        for key,net in models.items():
            a=np.load(O/f"{key}_pixel_l{j}_d{record['draw']}.npz")['codes'];sp=sps[key];losses[key].append(error(a,sp)@w)
            if j in [0,4,8] and record['draw']==0:
                with torch.inference_mode():raw=net(torch.from_numpy(inp[:128])).numpy().reshape(4,32,2).astype(float)
                err=float(abs((raw-sp['mean'])*float(sp['scale'])-a[:4]).max());assert err==0;inference.append(dict(key=key,level_index=j,max_error=err))
    for k,seed in enumerate(pixel['seeds']):
        a=np.mean(losses[f's{seed}_shared'],0);b=np.mean(losses[f's{seed}_mono'],0);replayed[k,j]=a-b;pixel_risks.append(dict(seed=int(seed),sigma=float(sigma),shared_risk=float(a.mean()),mono_risk=float(b.mean())))
assert abs(replayed-pixel['background_gap']).max()<1e-14
report=dict(status='verified',hashes=True,predictions_before_test=True,bottleneck=checks,pixel_input_hashes=len(records),pixel_saved_code_risks='all replayed',sampled_pixel_saved_weight_inference=inference,pixel_absolute_risks=pixel_risks)
(O/'verification.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(status='verified',seeds=len(checks),pixel_hashes=len(records),sampled_inference_checks=len(inference)),indent=2))
