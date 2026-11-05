import json,hashlib,itertools,time,shutil,copy,pickle
from pathlib import Path
import numpy as np
import torch
from scipy.special import ndtr
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;ROOT=H.parents[1];O=H/'run_v1'
B=np.array(list(itertools.product([0.,1.],repeat=5)));cnt=B.sum(1);prob=.2**cnt*.8**(5-cnt)
P=np.arange(2,33)*.025;S=np.r_[np.arange(1,81)*.005,np.arange(17,61)*.025]
def js(path,obj):path.write_text(json.dumps(obj,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def render(data,ids,seed):
    rng=np.random.default_rng(seed);yy,xx=np.mgrid[:32,:32];out=[]
    centres=[(6,6),(16,6),(26,6),(9,23),(23,23)]
    for idx in ids:
        gray=data[int(idx)].astype(np.float32).mean(2)/255;base=np.repeat((.05+.20*gray)[None,:,:],3,axis=0)
        masks=[];intens=rng.uniform(.75,.95,5)
        for i,(cx,cy) in enumerate(centres):
            dx,dy=rng.integers(-1,2,2);x=xx-cx-dx;y=yy-cy-dy
            if i==0:mask=x*x+y*y<=9
            elif i==1:mask=(abs(x)<=1)&(abs(y)<=3)
            elif i==2:mask=((abs(x)<=1)&(abs(y)<=3))|((abs(y)<=1)&(abs(x)<=3))
            elif i==3:mask=(x*x+y*y<=12)&(x*x+y*y>=5)
            else:mask=(y>=-3)&(y<=3)&(abs(x)<=(y+3)/2)
            masks.append(mask)
        for b in B:
            image=base.copy()
            for i in np.flatnonzero(b):image[:,masks[i]]=intens[i]
            out.append(image)
    return np.stack(out).astype(np.float32)
def model():return torch.nn.Sequential(torch.nn.Conv2d(3,8,5,2,2),torch.nn.ReLU(),torch.nn.Conv2d(8,16,3,2,1),torch.nn.ReLU(),torch.nn.Flatten(),torch.nn.Linear(1024,32),torch.nn.ReLU(),torch.nn.Linear(32,2))
def infer(net,x):
    net.eval()
    with torch.inference_mode():return np.concatenate([net(torch.from_numpy(x[i:i+128])).numpy() for i in range(0,len(x),128)]).reshape(-1,32,2).astype(float)
def perstate(code,spec,s):
    V=spec['V'];t=spec['thresholds'];modes=spec['modes'];mu=code@V
    norm=np.linalg.norm(V,axis=0);norm=np.where(norm>0,norm,1.)
    e=(mu>t)!=B[None,:,:] if s==0 else ndtr(-(2*B[None,:,:]-1)*(mu-t)/(s*norm))
    e=e.astype(float);e[:,:,modes==0]=B[None,:,modes==0];e[:,:,modes==1]=1-B[None,:,modes==1]
    return e.sum(2)
def risk(code,spec,s):return float(perstate(code,spec,s).mean(0)@prob)
def root(cd,specs,k):
    grid=np.r_[0,S];gap=lambda s:risk(cd[f'sharing{k}'],specs[f'sharing{k}'],s)-risk(cd['mono'],specs['mono'],s)
    vals=[gap(s) for s in grid];out=[]
    for a,b,ga,gb in zip(grid[:-1],grid[1:],vals[:-1],vals[1:]):
        if ga<0<gb:out.append(float(brentq(gap,a,b)))
    return out
def curves(cd,specs):
    pr=P[None,:]**cnt[:,None]*(1-P[None,:])**(5-cnt[:,None]);out=np.zeros((3,len(S),len(P)))
    for j,s in enumerate(S):
        mono=perstate(cd['mono'],specs['mono'],s).mean(0)
        for k in range(3):out[k,j]=(perstate(cd[f'sharing{k}'],specs[f'sharing{k}'],s).mean(0)-mono)@pr
    return out
def first_bracket(curve):
    q=np.flatnonzero((curve[:-1]<0)&(curve[1:]>=0))
    return S[q[0]:q[0]+2].tolist() if len(q) else None
def main():
    O.mkdir(exist_ok=False);shutil.copy(__file__,O/'source_snapshot.py');shutil.copy(H/'PROTOCOL.md',O/'PROTOCOL.md')
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    src=ROOT/'project1_toy/learned_frequency_boundary_20261009/recovery_v2';specs={}
    for name,file in [('mono','mono_p0.20.npz')]+[(f'sharing{k}',f'p0.20_start{k}.npz') for k in range(3)]:
        a=np.load(src/file);specs[name]={key:a[key] for key in ['W','V','thresholds','modes']};np.savez_compressed(O/f'{name}_spec.npz',**specs[name])
    ideal={name:(B@spec['W'].T)[None,:,:] for name,spec in specs.items()};ip=curves(ideal,specs)
    js(O/'pretraining_prediction.json',dict(time_ns=time.time_ns(),roots=[root(ideal,specs,k) for k in range(3)],spec_hashes={n:sha(O/f'{n}_spec.npz') for n in specs}))
    cache=ROOT/'cache/visual_boundary_data/cifar-10-batches-py'
    def load(fn):
        with (cache/fn).open('rb') as f:a=pickle.load(f,encoding='bytes')
        return a[b'data'].reshape(-1,3,32,32).transpose(0,2,3,1)
    train=np.concatenate([load(f'data_batch_{i}') for i in range(1,6)]);test=load('test_batch')
    prior=np.load(ROOT/'project1_toy/visual_detection_boundary_20261008/run_v1/split_ids.npz');rng=np.random.default_rng(20261090)
    pool=np.setdiff1d(np.arange(len(train)),np.r_[prior['train'],prior['calibration']]);order=rng.permutation(pool)
    testpool=np.setdiff1d(np.arange(len(test)),prior['test']);ids=dict(train=order[:64],calibration=order[64:96],test=rng.permutation(testpool)[:128]);np.savez_compressed(O/'split_ids.npz',**ids)
    X=render(train,ids['train'],20261093);C=render(train,ids['calibration'],20261094);np.savez_compressed(O/'development_images.npz',train=X,calibration=C,states=B)
    torch.manual_seed(20261092);initial=copy.deepcopy(model().state_dict());codes={};histories={};complete=True
    for name,spec in specs.items():
        net=model();net.load_state_dict(initial);optimizer=torch.optim.Adam(net.parameters(),lr=.005)
        y=torch.from_numpy(np.tile(B@spec['W'].T,(64,1)).astype(np.float32));x=torch.from_numpy(X);weight=torch.from_numpy(np.tile(32*prob,64).astype(np.float32));gen=torch.Generator().manual_seed(20261095)
        start=time.monotonic();history=[];timed=False
        for ep in range(80):
            net.train();order=torch.randperm(len(x),generator=gen);total=0.
            for off in range(0,len(x),128):
                if time.monotonic()-start>=300:timed=True;break
                batch=order[off:off+128];optimizer.zero_grad();loss=(((net(x[batch])-y[batch])**2).sum(1)*weight[batch]).mean()
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite training loss')
                loss.backward();optimizer.step();total+=float(loss.detach())*len(batch)
            history.append(dict(epoch=ep+1,loss=total/len(x),completed=not timed,seconds=time.monotonic()-start));js(O/f'{name}_history.json',history)
            if timed:break
        torch.save(net.state_dict(),O/f'{name}_model.pt');codes[name]=infer(net,C);np.savez_compressed(O/f'{name}_calibration.npz',codes=codes[name],states=B);histories[name]=history;complete&=not timed
        print(name,'completed',len(history),'epochs;loss',history[-1]['loss'],'timeout',timed,flush=True)
    prediction=dict(training_complete=complete,ideal_roots=[root(ideal,specs,k) for k in range(3)],calibration_roots=[root(codes,specs,k) for k in range(3)],calibration_clean_gaps=[risk(codes[f'sharing{k}'],specs[f'sharing{k}'],0)-risk(codes['mono'],specs['mono'],0) for k in range(3)],final_window={n:dict(previous10=float(np.mean([a['loss'] for a in h[-20:-10]])),final10=float(np.mean([a['loss'] for a in h[-10:]]))) for n,h in histories.items()})
    cp=curves(codes,specs);np.savez_compressed(O/'prediction.npz',ideal_gap=ip,calibration_gap=cp,p=P,sigma=S);js(O/'prediction.json',prediction)
    freeze={p.name:sha(p) for p in O.iterdir() if p.is_file()};js(O/'frozen_prediction_hashes.json',dict(time_ns=time.time_ns(),hashes=freeze))
    print('FROZEN',json.dumps(prediction),flush=True)
    if not complete:js(O/'results.json',dict(status='training_failed',prediction=prediction,test_not_scored=True));return
    T=render(test,ids['test'],20261096);np.savez_compressed(O/'test_images.npz',images=T,states=B);tc={}
    for name in specs:
        net=model();net.load_state_dict(torch.load(O/f'{name}_model.pt',weights_only=True));tc[name]=infer(net,T);np.savez_compressed(O/f'{name}_test_codes.npz',codes=tc[name],states=B)
    noise=np.random.default_rng(20261097).normal(size=(128,32,16,2));np.savez_compressed(O/'test_noise.npz',noise=noise)
    losses=np.zeros((3,len(S),128,32));pr=P[None,:]**cnt[:,None]*(1-P[None,:])**(5-cnt[:,None])
    for i,s in enumerate(S):
        errors={}
        for name,sp in specs.items():
            pred=(tc[name][:,:,None,:]+s*noise)@sp['V']>sp['thresholds'];pred[...,sp['modes']==0]=False;pred[...,sp['modes']==1]=True
            errors[name]=(pred!=B[None,:,None,:]).sum(3).mean(2)
        for k in range(3):losses[k,i]=errors[f'sharing{k}']-errors['mono']
    mc=losses.mean(2)@pr;exact=curves(tc,specs);p2=losses@prob;means=p2.mean(2)
    cleanbg=np.array([(perstate(tc[f'sharing{k}'],specs[f'sharing{k}'],0)-perstate(tc['mono'],specs['mono'],0))@prob for k in range(3)])
    rng=np.random.default_rng(20261098);boots=[]
    for j in range(512):
        take=rng.integers(0,128,128);values=p2[:,:,take].mean(2);mid=[]
        for k in range(3):
            bracket=first_bracket(values[k]);mid.append(np.mean(bracket) if bracket else np.nan)
        boots.append(mid)
    boots=np.array(boots);outcomes=[]
    for k in range(3):
        bracket=first_bracket(means[k]);mid=np.mean(bracket) if bracket else None;ir=prediction['ideal_roots'][k];cr=prediction['calibration_roots'][k];ie=abs(mid-ir[0]) if mid is not None and ir else None;ce=abs(mid-cr[0]) if mid is not None and cr else None
        outcomes.append(dict(start=k,clean_gap=float(cleanbg[k].mean()),observed_bracket=bracket,ideal_root=ir[0] if ir else None,calibration_root=cr[0] if cr else None,ideal_error=ie,calibration_error=ce,passed=bool(cleanbg[k].mean()<0 and ie is not None and ie<=.025),bootstrap_resolved=int(np.isfinite(boots[:,k]).sum()),bootstrap_interval=np.nanquantile(boots[:,k],[.025,.975]).tolist() if np.isfinite(boots[:,k]).sum()>=.95*512 else None))
    pairwise={}
    for low,high in [(1,2),(2,0),(1,0)]:
        d=boots[:,high]-boots[:,low];valid=np.isfinite(d);interval=np.quantile(d[valid],[.025,.975]).tolist() if valid.sum()>=.95*512 else None
        pairwise[f'{high}_minus_{low}']=dict(resolved=int(valid.sum()),interval=interval,separated=bool(interval is not None and interval[0]>0))
    mids=[np.mean(a['observed_bracket']) if a['observed_bracket'] else np.nan for a in outcomes]
    result=dict(status='complete',outcomes=outcomes,all_ideal_predictions_passed=all(a['passed'] for a in outcomes),point_order_preserved=bool(mids[1]<mids[2]<mids[0]),pairwise_bootstrap=pairwise,all_crossings_separated=all(d['separated'] for d in pairwise.values()),scope='Prescribed learned-toy code targets; four CNNs, one initialization, new backgrounds, code noise only.')
    np.savez_compressed(O/'test_results.npz',p=P,sigma=S,state_background_gaps=losses,simulation_gap=mc,test_exact_gap=exact,clean_background_gap=cleanbg,bootstrap=boots)
    js(O/'results.json',result)
    fig,axs=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for k,ax in enumerate(axs):
        ax.plot(S,ip[k,:,6],color='black',label='Ideal geometry prediction');ax.plot(S,cp[k,:,6],color='green',ls='--',label='Calibration prediction');ax.scatter(S,means[k],s=8,label='Held-out image simulation')
        ax.axhline(0,color='gray',lw=.8);ax.set(xlim=(0,.4),title=f'Learned code start{k}; pass={outcomes[k]["passed"]}',xlabel='Code noise sigma',ylabel='Sharing minus mono errors');ax.legend(fontsize=7)
    fig.suptitle('Three pre-specified crossing predictions through one CNN training setup, p=.2');fig.savefig(O/'crossing_transfer.png',dpi=170);plt.close(fig)
    print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
