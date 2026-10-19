"""One registered end-to-end concept-detection experiment; no code targets."""
import copy, hashlib, importlib.util, json, pickle, shutil, time
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H = Path(__file__).resolve().parent
ROOT = H.parents[1]
O = H / 'run_v1'
source = ROOT / 'project1_toy/visual_learned_boundaries_20261009/run.py'
module_spec = importlib.util.spec_from_file_location('existing_visual_utils', source)
u = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(u)
B, PROB, P, S = u.B, u.prob, u.P, u.S

def save_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding='utf-8')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def unit_heads(angles):
    return torch.stack((angles.cos(), angles.sin()), dim=0)

def normalized(raw, weights):
    mean = (raw * weights[:, None]).sum(0) / weights.sum()
    centered = raw - mean
    energy = (centered.square().sum(1) * weights).sum() / weights.sum()
    return centered * torch.sqrt(2 / energy.clamp_min(1e-12))

def raw_infer(net, x):
    return u.infer(net, x)

def perstate(code, spec, sigma):
    score = code @ spec['V'] - spec['thresholds']
    if sigma == 0:
        errors = ((score > 0) != B[None, :, :]).astype(float)
    else:
        errors = ndtr(-(2 * B[None, :, :] - 1) * score / sigma)
    errors[..., spec['modes'] == 0] = B[None, :, spec['modes'] == 0]
    return errors.sum(-1)

def curves(codes, specs):
    state_weights = P[None, :] ** B.sum(1)[:, None] * (1-P[None, :]) ** (5-B.sum(1)[:, None])
    return np.array([(perstate(codes['shared'], specs['shared'], s).mean(0) -
                      perstate(codes['mono'], specs['mono'], s).mean(0)) @ state_weights for s in S])

def roots(codes, specs):
    def gap(s):
        return float((perstate(codes['shared'], specs['shared'], s).mean(0) -
                      perstate(codes['mono'], specs['mono'], s).mean(0)) @ PROB)
    grid = np.r_[0, S]
    values = [gap(s) for s in grid]
    return [float(brentq(gap, a, b)) for a,b,fa,fb in zip(grid[:-1],grid[1:],values[:-1],values[1:]) if fa < 0 < fb]

def bracket(values):
    ix = np.flatnonzero((values[:-1] < 0) & (values[1:] >= 0))
    return S[ix[0]:ix[0]+2].tolist() if len(ix) else None

def main():
    O.mkdir(exist_ok=False)
    shutil.copy(__file__, O/'source_snapshot.py')
    shutil.copy(source, O/'utility_source_snapshot.py')
    shutil.copy(H/'PROTOCOL.md', O/'PROTOCOL.md')
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    cache = ROOT/'cache/visual_boundary_data/cifar-10-batches-py'
    def load(name):
        with (cache/name).open('rb') as f:
            data = pickle.load(f, encoding='bytes')
        return data[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
    train = np.concatenate([load(f'data_batch_{i}') for i in range(1,6)])
    test = load('test_batch')
    prior = [np.load(ROOT / f'project1_toy/{folder}/run_v1/split_ids.npz') for folder in
             ['visual_detection_boundary_20261008','visual_learned_boundaries_20261009']]
    train_used = np.concatenate([np.r_[a['train'],a['calibration']] for a in prior])
    test_used = np.concatenate([a['test'] for a in prior])
    rng = np.random.default_rng(20261112)
    order = rng.permutation(np.setdiff1d(np.arange(len(train)),train_used))
    ids = dict(train=order[:64], calibration=order[64:96],
               test=rng.permutation(np.setdiff1d(np.arange(len(test)),test_used))[:128])
    np.savez_compressed(O/'split_ids.npz', **ids)
    X = u.render(train, ids['train'],20261113)
    C = u.render(train, ids['calibration'],20261114)
    np.savez_compressed(O/'development_images.npz', train=X, calibration=C, states=B)
    labels = torch.from_numpy(np.tile(B,(64,1)).astype(np.float32))
    weights = torch.from_numpy(np.tile(32*PROB,64).astype(np.float32))
    images = torch.from_numpy(X)
    torch.manual_seed(20261110)
    initial = copy.deepcopy(u.model().state_dict())
    specs, codes, affine_codes, models, normalizers, fits, histories = {},{},{},{},{},{},{}
    for name in ['shared','mono']:
        net=u.model();net.load_state_dict(initial)
        angles = torch.nn.Parameter(torch.tensor(np.arange(5)*2*np.pi/5,dtype=torch.float32)) if name=='shared' else None
        thresholds=torch.nn.Parameter(torch.zeros(5 if name=='shared' else 2))
        params=list(net.parameters())+[thresholds]+([angles] if angles is not None else [])
        optimizer=torch.optim.Adam(params,lr=.005)
        generator=torch.Generator().manual_seed(20261111)
        start=time.monotonic();history=[];timed=False
        for epoch in range(80):
            order=torch.randperm(len(images),generator=generator);total=0.;net.train()
            for off in range(0,len(images),128):
                if time.monotonic()-start>=300:
                    timed=True;break
                take=order[off:off+128];optimizer.zero_grad()
                h=normalized(net(images[take]),weights[take])
                V=unit_heads(angles) if name=='shared' else torch.eye(2)
                target=labels[take] if name=='shared' else labels[take,:2]
                logits=5*(h@V-thresholds)
                loss=(torch.nn.functional.binary_cross_entropy_with_logits(logits,target,reduction='none').mean(1)*weights[take]).mean()
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
                loss.backward();optimizer.step();total+=float(loss.detach())*len(take)
            history.append(dict(epoch=epoch+1,loss=total/len(images),completed=not timed,seconds=time.monotonic()-start))
            save_json(O/f'{name}_history.json',history)
            if (epoch+1)%20==0 or timed: print(name,history[-1],flush=True)
            if timed:break
        torch.save(net.state_dict(),O/f'{name}_model.pt')
        histories[name]=history
        if timed:
            save_json(O/'results.json',dict(status='training_failed',test_not_scored=True));return
        raw=raw_infer(net,X);mean=(raw.mean(0)*PROB[:,None]).sum(0)
        energy=float(((raw-mean)**2).sum(-1).mean(0)@PROB);scale=float(np.sqrt(2/energy))
        normalizers[name]=dict(mean=mean.tolist(),scale=scale,raw_centered_energy=energy)
        h=(raw-mean)*scale
        V=unit_heads(angles).detach().numpy().astype(float) if name=='shared' else np.c_[np.eye(2),np.zeros((2,3))]
        t=thresholds.detach().numpy().astype(float)
        if name=='mono':t=np.r_[t,np.zeros(3)]
        sp=dict(V=V,thresholds=t,modes=np.ones(5,dtype=int)*2 if name=='shared' else np.r_[2,2,0,0,0])
        specs[name]=sp;models[name]=net
        np.savez_compressed(O/f'{name}_spec.npz',**sp,mean=mean,scale=scale)
        codes[name]=(raw_infer(net,C)-mean)*scale
        np.savez_compressed(O/f'{name}_development_codes.npz',train=h,calibration=codes[name],states=B)
        design=np.c_[np.ones(32),B]
        weighted=design*np.sqrt(PROB[:,None])
        coefficients=np.linalg.lstsq(weighted,h.mean(0)*np.sqrt(PROB[:,None]),rcond=None)[0]
        fitted=design@coefficients
        affine_codes[name]=fitted[None,:,:]
        residual=float(((codes[name]-fitted)**2).sum(-1).mean(0)@PROB)
        cal_energy=float((codes[name]**2).sum(-1).mean(0)@PROB)
        fits[name]=dict(coefficients=coefficients.tolist(),calibration_residual_energy=residual,
                        calibration_residual_ratio=residual/cal_energy,calibration_energy=cal_energy,
                        training_energy=float((h**2).sum(-1).mean(0)@PROB))
    cp=curves(codes,specs);ap=curves(affine_codes,specs)
    pred=dict(time_ns=time.time_ns(),calibration_roots=roots(codes,specs),affine_roots=roots(affine_codes,specs),
              normalizers=normalizers,affine_fit=fits,calibration_clean_gap=float((perstate(codes['shared'],specs['shared'],0)-perstate(codes['mono'],specs['mono'],0)).mean(0)@PROB))
    np.savez_compressed(O/'prediction.npz',p=P,sigma=S,calibration_gap=cp,affine_gap=ap)
    save_json(O/'prediction.json',pred)
    save_json(O/'frozen_prediction_hashes.json',dict(time_ns=time.time_ns(),hashes={p.name:sha(p) for p in O.iterdir() if p.is_file()}))
    print('PREDICTIONS FROZEN',json.dumps(pred),flush=True)
    T=u.render(test,ids['test'],20261115)
    np.savez_compressed(O/'test_images.npz',images=T,states=B)
    tc={}
    for name in specs:
        norm=normalizers[name];tc[name]=(raw_infer(models[name],T)-np.array(norm['mean']))*norm['scale']
        np.savez_compressed(O/f'{name}_test_codes.npz',codes=tc[name],states=B)
    noise=np.random.default_rng(20261116).normal(size=(128,32,16,2))
    np.savez_compressed(O/'test_noise.npz',noise=noise)
    losses=np.zeros((len(S),128,32))
    for k,s in enumerate(S):
        errors={}
        for name,sp in specs.items():
            detected=(tc[name][:,:,None,:]+s*noise)@sp['V']>sp['thresholds']
            detected[...,sp['modes']==0]=False
            errors[name]=(detected!=B[None,:,None,:]).sum(-1).mean(2)
        losses[k]=errors['shared']-errors['mono']
    stateweights=P[None,:]**B.sum(1)[:,None]*(1-P[None,:])**(5-B.sum(1)[:,None])
    heat=losses.mean(1)@stateweights
    atp=losses@PROB;observed=atp.mean(1);observed_bracket=bracket(observed)
    clean_bg=(perstate(tc['shared'],specs['shared'],0)-perstate(tc['mono'],specs['mono'],0))@PROB
    rng=np.random.default_rng(20261117);boots=[];indices=[]
    for _ in range(512):
        take=rng.integers(0,128,128);indices.append(take);bb=bracket(atp[:,take].mean(1));boots.append(np.mean(bb) if bb else np.nan)
    boots=np.array(boots);valid=np.isfinite(boots)
    midpoint=float(np.mean(observed_bracket)) if observed_bracket else None
    def assessment(key,prediction_curve):
        rr=pred[key];err=abs(midpoint-rr[0]) if midpoint is not None and rr else None
        curve_error=float(abs(observed-prediction_curve[:,6]).max())
        return dict(predicted_root=rr[0] if rr else None,absolute_root_error=err,
                    crossing_pass=bool(clean_bg.mean()<0 and err is not None and err<=.025),
                    max_curve_error=curve_error,curve_pass=curve_error<=.03)
    result=dict(status='complete',clean_shared_risk=float(perstate(tc['shared'],specs['shared'],0).mean(0)@PROB),
                clean_mono_risk=float(perstate(tc['mono'],specs['mono'],0).mean(0)@PROB),
                clean_gap=float(clean_bg.mean()),observed_bracket=observed_bracket,
                calibration_assessment=assessment('calibration_roots',cp),affine_assessment=assessment('affine_roots',ap),
                bootstrap_resolved=int(valid.sum()),bootstrap_interval=np.quantile(boots[valid],[.025,.975]).tolist() if valid.sum()>=.95*512 else None,
                head_cosines=(specs['shared']['V'].T@specs['shared']['V']).tolist(),
                scope='One initialization; labels train codes; synthetic marks; matched centered training signal energy; frozen unit heads; Gaussian code noise.')
    exact=curves(tc,specs)
    np.savez_compressed(O/'test_results.npz',p=P,sigma=S,state_background_gap=losses,simulation_gap=heat,
                        test_conditional_gap=exact,clean_background_gap=clean_bg,bootstrap=boots,bootstrap_indices=np.array(indices))
    save_json(O/'results.json',result)
    fig,ax=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
    plot=ax[0].pcolormesh(P,S,heat,cmap='RdBu_r',vmin=-1,vmax=1,shading='auto')
    if cp.min()<0<cp.max():ax[0].contour(P,S,cp,levels=[0],colors='black')
    if ap.min()<0<ap.max():ax[0].contour(P,S,ap,levels=[0],colors='limegreen',linestyles='dashed')
    ax[0].set(xlabel='Evaluation concept frequency p',ylabel='Code noise sigma',title='Task-trained codes; training p=.2')
    fig.colorbar(plot,ax=ax[0],label='Shared minus mono detection errors')
    ax[1].plot(S,cp[:,6],color='black',label='Frozen calibration prediction')
    ax[1].plot(S,ap[:,6],color='green',ls='--',label='Training affine-code approximation')
    ax[1].scatter(S,observed,s=10,label='Held-out simulation')
    ax[1].axhline(0,color='gray',lw=.7)
    ax[1].set(xlabel='Code noise sigma',ylabel='Shared minus mono errors',title='Primary test at p=.2')
    ax[1].legend(fontsize=8)
    fig.savefig(O/'boundary.png',dpi=170);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
