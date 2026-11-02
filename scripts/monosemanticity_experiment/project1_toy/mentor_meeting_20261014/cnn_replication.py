"""Two added encoder seeds, frozen bottleneck predictions, descriptive pixel noise."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import copy,importlib.util,json,hashlib,shutil,time
import numpy as np
import torch
from scipy.special import ndtr
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;OLD=H.parent/'task_training_frequency_20261009/run_v1';O=H/'cnn_replication_v1'
spec=importlib.util.spec_from_file_location('task_functions',H.parent/'task_learned_visual_20261009/run.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
B=q.B;p=.2;w=p**B.sum(1)*(1-p)**(5-B.sum(1));S=q.S
def js(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf8')
def error(c,sp,s):
    margin=c@sp['V']-sp['thresholds'];norm=np.linalg.norm(sp['V'],axis=0);norm[norm==0]=1
    e=((margin>0)!=B[None,:,:]).astype(float) if s==0 else ndtr(-(2*B[None,:,:]-1)*margin/(s*norm))
    e[...,sp['modes']==0]=B[None,:,sp['modes']==0];return e.sum(-1)
def gap(cs,sps,s):return float((error(cs['shared'],sps['shared'],s)-error(cs['mono'],sps['mono'],s)).mean(0)@w)
def root(cs,sps):
    vals=[gap(cs,sps,s) for s in np.r_[0,S]];grid=np.r_[0,S];return [float(brentq(lambda s:gap(cs,sps,s),a,b)) for a,b,fa,fb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]) if fa<0<fb]
def bracket(curve,grid):
    ix=np.flatnonzero((curve[:-1]<0)&(curve[1:]>=0));return grid[ix[0]:ix[0]+2].tolist() if len(ix) else None
def main():
    O.mkdir(exist_ok=False);shutil.copy(__file__,O/'source_snapshot.py');shutil.copy(H/'CNN_REPLICATION_PROTOCOL.md',O/'PROTOCOL.md');shutil.copy(H.parent/'task_learned_visual_20261009/run.py',O/'task_utility_snapshot.py')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    dev=np.load(OLD/'development_images.npz');X,C=dev['train'],dev['calibration'];images=torch.from_numpy(X);labels=torch.from_numpy(np.tile(B,(64,1)).astype(np.float32));weights=torch.from_numpy(np.tile(32*w,64).astype(np.float32))
    seeds=[20261110,2026101420,2026101430];models={};specs={};cal={};pred=[]
    for seed in seeds:
        torch.manual_seed(seed);initial=copy.deepcopy(q.u.model().state_dict());specs[seed]={};cal[seed]={}
        for name in ['shared','mono']:
            key=f's{seed}_{name}';net=q.u.model();net.load_state_dict(initial)
            if seed==20261110:
                net.load_state_dict(torch.load(OLD/f'p0.20_{name}_model.pt',weights_only=True));sp=dict(np.load(OLD/f'p0.20_{name}_spec.npz'));history=json.loads((OLD/f'p0.20_{name}_history.json').read_text())
                traincodes=np.load(OLD/f'p0.20_{name}_development_codes.npz')['train']
            else:
                angles=torch.nn.Parameter(torch.tensor(np.arange(5)*2*np.pi/5,dtype=torch.float32)) if name=='shared' else None;t=torch.nn.Parameter(torch.zeros(5 if name=='shared' else 2))
                opt=torch.optim.Adam(list(net.parameters())+[t]+([angles] if angles is not None else []),lr=.005);gen=torch.Generator().manual_seed(seed+1);history=[];start=time.monotonic()
                for ep in range(80):
                    order=torch.randperm(len(images),generator=gen);losses=[]
                    for take in order.split(128):
                        if time.monotonic()-start>300:raise RuntimeError(f'Training cap {key}; no test scored')
                        opt.zero_grad();h=q.normalized(net(images[take]),weights[take]);V=q.unit_heads(angles) if angles is not None else torch.eye(2);target=labels[take] if name=='shared' else labels[take,:2]
                        loss=(torch.nn.functional.binary_cross_entropy_with_logits(5*(h@V-t),target,reduction='none').mean(1)*weights[take]).mean();assert torch.isfinite(loss);loss.backward();opt.step();losses.append(float(loss.detach()))
                    history.append(dict(epoch=ep+1,loss=float(np.mean(losses)),completed=True))
                raw=q.raw_infer(net,X);mean=(raw.mean(0)*w[:,None]).sum(0);scale=float(np.sqrt(2/(((raw-mean)**2).sum(-1).mean(0)@w)));traincodes=(raw-mean)*scale
                V=q.unit_heads(angles).detach().numpy().astype(float) if angles is not None else np.c_[np.eye(2),np.zeros((2,3))];th=t.detach().numpy().astype(float)
                sp=dict(V=V,thresholds=th if name=='shared' else np.r_[th,0,0,0],modes=np.full(5,2) if name=='shared' else np.r_[2,2,0,0,0],mean=mean,scale=scale)
            torch.save(net.state_dict(),O/f'{key}.pt');np.savez_compressed(O/f'{key}_spec.npz',**sp);js(O/f'{key}_history.json',history);models[key]=net;specs[seed][name]=sp
            cal[seed][name]=(q.raw_infer(net,C)-sp['mean'])*float(sp['scale']);np.savez_compressed(O/f'{key}_development.npz',train=traincodes,calibration=cal[seed][name]);print('TRAINED',key,flush=True)
        pred.append(dict(seed=seed,reused=seed==20261110,calibration_roots=root(cal[seed],specs[seed]),calibration_clean_gap=gap(cal[seed],specs[seed],0)))
    js(O/'prediction.json',dict(time_ns=time.time_ns(),predictions=pred));js(O/'frozen_hashes.json',dict(time_ns=time.time_ns(),hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in O.iterdir() if f.is_file()}))
    T=np.load(OLD/'test_images.npz')['images'];noise=np.load(OLD/'test_noise.npz')['noise'];test={};outcomes=[];code_gaps=[]
    for seed in seeds:
        test[seed]={};errs={}
        for name,sp in specs[seed].items():
            key=f's{seed}_{name}';code=(q.raw_infer(models[key],T)-sp['mean'])*float(sp['scale']);test[seed][name]=code;np.savez_compressed(O/f'{key}_test_codes.npz',codes=code)
        saved=[]
        for sigma in S:
            for name,sp in specs[seed].items():
                dec=(test[seed][name][:,:,None,:]+sigma*noise)@sp['V']>sp['thresholds'];dec[...,sp['modes']==0]=False;errs[name]=(dec!=B[None,:,None,:]).sum(-1).mean(2)
            saved.append(errs['shared']-errs['mono'])
        saved=np.array(saved);mc=saved.mean(1)@w;cp=np.array([gap(cal[seed],specs[seed],s) for s in S]);bb=bracket(mc,S);roots_=next(x['calibration_roots'] for x in pred if x['seed']==seed);re=abs(roots_[0]-np.mean(bb)) if bb and roots_ else None
        outcomes.append(dict(seed=seed,clean_shared=float(error(test[seed]['shared'],specs[seed]['shared'],0).mean(0)@w),clean_mono=float(error(test[seed]['mono'],specs[seed]['mono'],0).mean(0)@w),prediction=roots_,observed_bracket=bb,root_error=re,root_pass=bool(re is not None and re<=.025 and gap(test[seed],specs[seed],0)<0),curve_error=float(abs(cp-mc).max()),curve_pass=bool(abs(cp-mc).max()<=.03)))
        np.savez_compressed(O/f's{seed}_code_noise.npz',sigma=S,simulation=mc,calibration=cp,state_background_gap=saved);code_gaps.append(mc)
    js(O/'bottleneck_results.json',outcomes);print('BOTTLENECK',json.dumps(outcomes),flush=True)
    levels=np.array([0,.01,.02,.04,.08,.12,.2,.3,.4]);pixel=np.zeros((3,len(levels),128));pixelnoise=[]
    for j,sigma in enumerate(levels):
        drawloss={key:[] for key in models}
        for draw in range(1 if sigma==0 else 4):
            seednoise=2026101440+100*j+draw;rng=np.random.default_rng(seednoise);perturbed=T if sigma==0 else np.clip(T+np.float32(sigma)*rng.standard_normal(T.shape,dtype=np.float32),0,1)
            pixelnoise.append(dict(level_index=j,draw=draw,seed=seednoise,sigma=float(sigma),input_sha256=hashlib.sha256(perturbed.tobytes()).hexdigest()))
            for key,net in models.items():
                seed=int(key.split('_')[0][1:]);name=key.split('_')[1];sp=specs[seed][name];c=(q.raw_infer(net,perturbed)-sp['mean'])*float(sp['scale']);np.savez_compressed(O/f'{key}_pixel_l{j}_d{draw}.npz',codes=c)
                drawloss[key].append(error(c,sp,0)@w)
        for k,seed in enumerate(seeds):pixel[k,j]=np.mean(drawloss[f's{seed}_shared'],0)-np.mean(drawloss[f's{seed}_mono'],0)
        print('PIXEL',float(sigma),pixel[:,j].mean(1).tolist(),flush=True)
    np.savez_compressed(O/'pixel_results.npz',sigma=levels,seeds=np.array(seeds),background_gap=pixel);js(O/'pixel_noise_records.json',pixelnoise)
    result=dict(bottleneck=outcomes,pixel=[dict(seed=seed,gap=pixel[k].mean(1).tolist(),first_crossing_bracket=bracket(pixel[k].mean(1),levels)) for k,seed in enumerate(seeds)],scope='Three initializations on shared data; two newly trained pairs; four pixel draws/level; reused first-seed data/outcome; no pixel prediction.')
    js(O/'results.json',result)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for k,seed in enumerate(seeds):axes[0].plot(S,code_gaps[k],label=str(seed));axes[1].plot(levels,pixel[k].mean(1),'-o',label=str(seed))
    for ax in axes:ax.axhline(0,color='black',lw=.7);ax.set_ylabel('Shared minus mono expected errors');ax.legend(title='Encoder seed',fontsize=8)
    axes[0].set(title='Bottleneck noise; p_train=p_eval=.20',xlabel='Code noise sigma');axes[1].set(title='Clipped Gaussian pixel noise; descriptive',xlabel='Pixel noise sigma on [0,1] images')
    fig.savefig(O/'cnn_three_seeds_and_pixel_noise.png',dpi=170);plt.close(fig);print('COMPLETE',flush=True)
if __name__=='__main__':main()
