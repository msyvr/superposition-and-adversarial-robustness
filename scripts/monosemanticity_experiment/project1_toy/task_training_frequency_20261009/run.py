"""Matched p_train=p_eval comparison, four new CNNs plus archived p=.2 pair."""
import copy,hashlib,importlib.util,json,pickle,shutil,time
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

H=Path(__file__).resolve().parent;R=H.parents[1];O=H/'run_v1'
old=R/'project1_toy/task_learned_visual_20261009'
loader=importlib.util.spec_from_file_location('task_helpers',old/'run.py')
q=importlib.util.module_from_spec(loader);loader.loader.exec_module(q)
B,S=q.B,q.S;F=np.array([.1,.2,.4])

def js(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(p):return p**B.sum(1)*(1-p)**(5-B.sum(1))
def error(c,sp,s):
    score=c@sp['V']-sp['thresholds'];norm=np.linalg.norm(sp['V'],axis=0);norm[norm==0]=1
    e=((score>0)!=B[None,:,:]).astype(float) if s==0 else ndtr(-(2*B[None,:,:]-1)*score/(s*norm))
    e[...,sp['modes']==0]=B[None,:,sp['modes']==0]
    return e.sum(-1)
def gap(c,sp,p,s):return float((error(c['shared'],sp['shared'],s)-error(c['mono'],sp['mono'],s)).mean(0)@weights(p))
def root(c,sp,p):
    grid=np.r_[0,S];val=[gap(c,sp,p,s) for s in grid]
    return [float(brentq(lambda s:gap(c,sp,p,s),a,b)) for a,b,fa,fb in zip(grid[:-1],grid[1:],val[:-1],val[1:]) if fa<0<fb]
def bracket(v):
    ix=np.flatnonzero((v[:-1]<0)&(v[1:]>=0));return S[ix[0]:ix[0]+2].tolist() if len(ix) else None

def main():
    O.mkdir(exist_ok=False);shutil.copy(__file__,O/'source_snapshot.py');shutil.copy(H/'PROTOCOL.md',O/'PROTOCOL.md')
    shutil.copy(old/'run.py',O/'task_utility_snapshot.py');shutil.copy(q.source,O/'visual_utility_snapshot.py')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    dev=np.load(old/'run_v1/development_images.npz');X,C=dev['train'],dev['calibration']
    prior_ids=np.load(old/'run_v1/split_ids.npz')
    used=[]
    for folder in ['visual_detection_boundary_20261008','visual_learned_boundaries_20261009','task_learned_visual_20261009']:
        used.extend(np.load(R/f'project1_toy/{folder}/run_v1/split_ids.npz')['test'])
    cache=R/'cache/visual_boundary_data/cifar-10-batches-py'
    with (cache/'test_batch').open('rb') as f:test=pickle.load(f,encoding='bytes')[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
    test_ids=np.random.default_rng(20261120).permutation(np.setdiff1d(np.arange(len(test)),used))[:128]
    np.savez_compressed(O/'split_ids.npz',train=prior_ids['train'],calibration=prior_ids['calibration'],test=test_ids)
    np.savez_compressed(O/'development_images.npz',train=X,calibration=C,states=B)
    torch.manual_seed(20261110);initial=copy.deepcopy(q.u.model().state_dict())
    imgs=torch.from_numpy(X);labels=torch.from_numpy(np.tile(B,(64,1)).astype(np.float32))
    models={};specs={};calibration={};affine={};predictions=[]
    for p in F:
        tag=f'p{p:.2f}';specs[tag]={};calibration[tag]={};affine[tag]={}
        wb=weights(p);w=torch.from_numpy(np.tile(32*wb,64).astype(np.float32))
        for name in ['shared','mono']:
            net=q.u.model();t=tag+'_'+name
            if p==.2:
                net.load_state_dict(torch.load(old/f'run_v1/{name}_model.pt',weights_only=True))
                sp=dict(np.load(old/f'run_v1/{name}_spec.npz'))
                history=json.loads((old/f'run_v1/{name}_history.json').read_text())
                normmean=sp['mean'];scale=float(sp['scale'])
                shutil.copy(old/f'run_v1/{name}_model.pt',O/f'{t}_model.pt')
                traincodes=np.load(old/f'run_v1/{name}_development_codes.npz')['train']
            else:
                net.load_state_dict(initial)
                angles=torch.nn.Parameter(torch.tensor(np.arange(5)*2*np.pi/5,dtype=torch.float32)) if name=='shared' else None
                thresholds=torch.nn.Parameter(torch.zeros(5 if name=='shared' else 2))
                opt=torch.optim.Adam(list(net.parameters())+[thresholds]+([angles] if angles is not None else []),lr=.005)
                gen=torch.Generator().manual_seed(20261111);start=time.monotonic();history=[];timed=False
                for ep in range(80):
                    order=torch.randperm(len(imgs),generator=gen);total=0.;net.train()
                    for off in range(0,len(imgs),128):
                        if time.monotonic()-start>=300:timed=True;break
                        take=order[off:off+128];opt.zero_grad();h=q.normalized(net(imgs[take]),w[take])
                        V=q.unit_heads(angles) if angles is not None else torch.eye(2)
                        target=labels[take] if name=='shared' else labels[take,:2]
                        loss=(torch.nn.functional.binary_cross_entropy_with_logits(5*(h@V-thresholds),target,reduction='none').mean(1)*w[take]).mean()
                        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
                        loss.backward();opt.step();total+=float(loss.detach())*len(take)
                    history.append(dict(epoch=ep+1,loss=total/len(imgs),completed=not timed,seconds=time.monotonic()-start));js(O/f'{t}_history.json',history)
                    if (ep+1)%20==0 or timed:print(t,history[-1],flush=True)
                    if timed:break
                torch.save(net.state_dict(),O/f'{t}_model.pt')
                if timed:js(O/'results.json',dict(status='training_failed',model=t,test_not_scored=True));return
                raw=q.raw_infer(net,X);normmean=(raw.mean(0)*wb[:,None]).sum(0)
                scale=float(np.sqrt(2/(((raw-normmean)**2).sum(-1).mean(0)@wb)))
                traincodes=(raw-normmean)*scale
                V=q.unit_heads(angles).detach().numpy().astype(float) if angles is not None else np.c_[np.eye(2),np.zeros((2,3))]
                th=thresholds.detach().numpy().astype(float)
                if name=='mono':th=np.r_[th,np.zeros(3)]
                sp=dict(V=V,thresholds=th,modes=np.full(5,2) if name=='shared' else np.r_[2,2,0,0,0],mean=normmean,scale=scale)
            js(O/f'{t}_history.json',history)
            np.savez_compressed(O/f'{t}_spec.npz',**sp)
            models[t]=net;specs[tag][name]=sp
            calibration[tag][name]=(q.raw_infer(net,C)-normmean)*scale
            np.savez_compressed(O/f'{t}_development_codes.npz',train=traincodes,calibration=calibration[tag][name],states=B)
            design=np.c_[np.ones(32),B];coeff=np.linalg.lstsq(design*np.sqrt(wb[:,None]),traincodes.mean(0)*np.sqrt(wb[:,None]),rcond=None)[0]
            affine[tag][name]=(design@coeff)[None,:,:]
            np.savez_compressed(O/f'{t}_affine.npz',coefficients=coeff,codes=affine[tag][name])
        predictions.append(dict(p_train=float(p),p_eval=float(p),calibration_roots=root(calibration[tag],specs[tag],p),affine_roots=root(affine[tag],specs[tag],p),
                                calibration_clean_gap=gap(calibration[tag],specs[tag],p,0),reused_p02=bool(p==.2)))
    cp=np.array([[gap(calibration[f'p{p:.2f}'],specs[f'p{p:.2f}'],p,s) for s in S] for p in F])
    ap=np.array([[gap(affine[f'p{p:.2f}'],specs[f'p{p:.2f}'],p,s) for s in S] for p in F])
    js(O/'prediction.json',dict(time_ns=time.time_ns(),predictions=predictions))
    np.savez_compressed(O/'prediction.npz',p_train=F,p_eval=F,sigma=S,calibration_gap=cp,affine_gap=ap)
    js(O/'frozen_prediction_hashes.json',dict(time_ns=time.time_ns(),hashes={f.name:sha(f) for f in O.iterdir() if f.is_file()}))
    print('FROZEN',json.dumps(predictions),flush=True)
    T=q.u.render(test,test_ids,20261121);np.savez_compressed(O/'test_images.npz',images=T,states=B)
    tc={}
    for p in F:
        tag=f'p{p:.2f}';tc[tag]={}
        for name,sp in specs[tag].items():
            t=tag+'_'+name;tc[tag][name]=(q.raw_infer(models[t],T)-sp['mean'])*float(sp['scale'])
            np.savez_compressed(O/f'{t}_test_codes.npz',codes=tc[tag][name],states=B)
    noise=np.random.default_rng(20261122).normal(size=(128,32,16,2));np.savez_compressed(O/'test_noise.npz',noise=noise)
    losses=np.empty((3,len(S),128,32));clean=np.empty((3,128));exact=np.empty((3,len(S)))
    for j,p in enumerate(F):
        tag=f'p{p:.2f}';clean[j]=(error(tc[tag]['shared'],specs[tag]['shared'],0)-error(tc[tag]['mono'],specs[tag]['mono'],0))@weights(p)
        for k,s in enumerate(S):
            errors={}
            for name,sp in specs[tag].items():
                decision=(tc[tag][name][:,:,None,:]+s*noise)@sp['V']>sp['thresholds'];decision[...,sp['modes']==0]=False
                errors[name]=(decision!=B[None,:,None,:]).sum(-1).mean(2)
            losses[j,k]=errors['shared']-errors['mono'];exact[j,k]=gap(tc[tag],specs[tag],p,s)
    perbackground=np.array([losses[j]@weights(p) for j,p in enumerate(F)]);observed=perbackground.mean(2)
    rng=np.random.default_rng(20261123);boots=[];indices=[]
    for _ in range(512):
        take=rng.integers(0,128,128);indices.append(take);bb=[bracket(v) for v in perbackground[:,:,take].mean(2)];boots.append([np.mean(b) if b else np.nan for b in bb])
    boots=np.array(boots);outcomes=[]
    for j,p in enumerate(F):
        bb=bracket(observed[j]);mid=float(np.mean(bb)) if bb else None;valid=np.isfinite(boots[:,j])
        def assess(which,curve):
            roots_=predictions[j][which];err=abs(mid-roots_[0]) if mid is not None and roots_ else None;ce=float(abs(observed[j]-curve).max())
            return dict(predicted_root=roots_[0] if roots_ else None,root_error=err,crossing_pass=bool(clean[j].mean()<0 and err is not None and err<=.025),max_curve_error=ce,curve_pass=ce<=.03)
        outcomes.append(dict(p_train=float(p),p_eval=float(p),clean_shared= float(error(tc[f'p{p:.2f}']['shared'],specs[f'p{p:.2f}']['shared'],0).mean(0)@weights(p)),
            clean_mono=float(error(tc[f'p{p:.2f}']['mono'],specs[f'p{p:.2f}']['mono'],0).mean(0)@weights(p)),clean_gap=float(clean[j].mean()),observed_bracket=bb,
            calibration=assess('calibration_roots',cp[j]),affine=assess('affine_roots',ap[j]),bootstrap_resolved=int(valid.sum()),
            bootstrap_interval=np.quantile(boots[valid,j],[.025,.975]).tolist() if valid.sum()>=.95*512 else None))
    np.savez_compressed(O/'test_results.npz',p_train=F,p_eval=F,sigma=S,state_background_gap=losses,simulation_gap=observed,
                        test_conditional_gap=exact,clean_background_gap=clean,bootstrap=boots,bootstrap_indices=np.array(indices))
    result=dict(status='complete',outcomes=outcomes,all_crossings_pass=all(x['calibration']['crossing_pass'] for x in outcomes),all_curves_pass=all(x['calibration']['curve_pass'] for x in outcomes),four_new_models=True,
                scope='Three discrete training probabilities, matched evaluation, one initialization; p=.2 weights reused; synthetic visual task and code noise.')
    js(O/'results.json',result)
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),constrained_layout=True)
    for j,(p,ax) in enumerate(zip(F,axes)):
        ax.plot(S,cp[j],color='black',label='Calibration prediction');ax.plot(S,ap[j],color='green',ls='--',label='Additive approximation');ax.scatter(S,observed[j],s=8,label='Held-out simulation');ax.axhline(0,color='gray',lw=.7)
        ax.set(title=f'Separately trained: p_train = p_eval = {p:.2f}',xlabel='Test code-noise sigma',ylabel='Shared minus mono detection errors');ax.legend(fontsize=7)
    fig.savefig(O/'matched_training_frequencies.png',dpi=160);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
