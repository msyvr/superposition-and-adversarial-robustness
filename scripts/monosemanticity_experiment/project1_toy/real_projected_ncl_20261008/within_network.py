"""Single predeclared operational semantic-sharing test; no TEST dataset."""
import argparse, datetime, json
from pathlib import Path
import numpy as np
import torch
from torchvision.datasets import CIFAR100
from torchvision.transforms import ToTensor
import run_clean_gate as clean
from run_prediction import Classifier

GRID=(0.,.04,.08,.12)
def main():
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,required=True)
    root=p.parse_args().root; out=root/'within_network_v1'; out.mkdir(exist_ok=False)
    torch.set_num_threads(8); clean.SEED=20261023
    clean.save(out/'provenance.json',dict(start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        script_sha256=clean.digest(__file__),protocol_sha256=clean.digest(root/'WITHIN_NETWORK_PROTOCOL.md'),
        checkpoint_sha256=clean.digest(root/'checkpoints'/clean.NAMES['NCL']),test_images_evaluated=0,
        post_outcome_followup=True,grid=GRID,directions=8))
    split=np.load(root/'clean_run_v1/split_indices.npz'); fit=split['fit']
    ids=split['validation'].reshape(100,50)[:,5:].reshape(-1)
    cache=np.load(root/'clean_run_v1/NCL/clean_train_features.npz')
    f=cache['features']; y=cache['labels']; train=f[fit]
    active=np.flatnonzero(train.std(0)>1e-6)
    if len(active)<128: raise RuntimeError('Not enough nondead coordinates for fixed test')
    k=int(round(.07*len(fit))); purity=np.full(f.shape[1],np.nan); cut=np.full(f.shape[1],np.nan)
    perm=np.random.default_rng(20261023).permutation(len(fit))
    for j in active:
        order=perm[np.argsort(-train[perm,j],kind='stable')]; chosen=order[:k]
        purity[j]=np.bincount(y[fit][chosen],minlength=100).max()/k; cut[j]=train[order[k-1],j]
    order=active[np.lexsort((active,purity[active]))]
    sets={'shared':order[:64],'selective':order[-64:]}
    np.savez(out/'selection.npz',fit=fit,evaluation_ids=ids,active=active,purity=purity,cutoffs=cut,
        positive_prevalence=(train>0).mean(0),**sets)
    heads={}
    for name,cols in sets.items():
        sub=out/name; sub.mkdir()
        heads[name]=clean.fit_probe(torch.tensor(train[:,cols]),torch.tensor(y[fit]),'cpu',sub)
    # Freeze selection and heads before corrupted evaluation.
    clean.save(out/'frozen_heads.json',{n:clean.digest(out/n/'probe.pt') for n in sets})
    ds=CIFAR100(str(root/'data'),train=True,download=False,transform=ToTensor())
    labels=np.array(ds.targets)[ids]; assert np.array_equal(labels,y[ids])
    model=Classifier(root,'NCL','cpu'); gen=torch.Generator().manual_seed(20261024)
    features=np.empty((len(ids),8,len(GRID),256),np.float32)
    logs={n:np.empty((len(ids),8,len(GRID),100),np.float32) for n in (*sets,'full')}
    pm=model.pixel_mean; ps=model.pixel_std
    with torch.inference_mode():
        for start in range(0,len(ids),32):
            b=ids[start:start+32]; x=torch.stack([ds[int(i)][0] for i in b])
            x=x[:,None].expand(-1,8,-1,-1,-1).reshape(-1,3,32,32)
            z=torch.randn(x.shape,generator=gen)
            for s,sigma in enumerate(GRID):
                v=model.backbone((x+sigma*z-pm)/ps)
                features[start:start+len(b),:,s]=v.reshape(len(b),8,256).numpy()
                logs['full'][start:start+len(b),:,s]=model.head((v-model.feature_mean)/model.feature_std).reshape(len(b),8,100).numpy()
                for n,cols in sets.items():
                    h,mean,std=heads[n]
                    logs[n][start:start+len(b),:,s]=h((v[:,cols]-mean)/std).reshape(len(b),8,100).numpy()
            if start%320==0: print('within network',start,len(ids),flush=True)
    np.savez_compressed(out/'native_features.npz',features=features,labels=labels,image_indices=ids)
    np.savez_compressed(out/'logits.npz',labels=labels,image_indices=ids,**logs)
    errors={n:(v.argmax(-1)!=labels[:,None,None]).mean(1) for n,v in logs.items()}
    delta=errors['selective']-errors['shared']; rng=np.random.default_rng(20261025); draws=[]
    groups=np.stack([np.flatnonzero(labels==c) for c in range(100)])
    for _ in range(2000):
        idx=groups[np.arange(100)[:,None],rng.integers(0,45,(100,45))].reshape(-1)
        draws.append(delta[idx].mean(0))
    draws=np.array(draws); lo,hi=np.quantile(draws,[.025/4,1-.025/4],axis=0)
    np.savez(out/'bootstrap.npz',draws=draws)
    clean.save(out/'results.json',dict(grid=GRID,errors={n:e.mean(0).tolist() for n,e in errors.items()},
        delta_selective_minus_shared=delta.mean(0).tolist(),simultaneous_lower=lo.tolist(),simultaneous_upper=hi.tolist(),
        clean_shared_advantage=bool(lo[0]>0),resolved_reversal=bool(lo[0]>0 and np.any(hi[1:]<0)),
        mean_purity={n:float(purity[c].mean()) for n,c in sets.items()},
        zero_rank_cutoffs={n:int((cut[c]==0).sum()) for n,c in sets.items()},
        limitations='Operational class selectivity, not ground-truth monosemanticity. One network, one probe seed. Post-outcome followup on reused validation images. Conditional image intervals. No causal isolation or prospective crossing forecast.'))
    print((out/'results.json').read_text(),flush=True)
if __name__=='__main__': main()
