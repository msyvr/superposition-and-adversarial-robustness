"""Bounded measurement-scale pilot, not an adversarial-training experiment."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import urllib.request,importlib.util,json,hashlib,shutil,time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'scale_v1'
def js(p,v):p.write_text(json.dumps(v,indent=2),encoding='utf8')
def count(z):
    mass=np.abs(z).mean(0);p=mass/mass.sum() if mass.sum()>0 else np.full(len(mass),np.nan)
    return float(np.exp(-(p[p>0]*np.log(p[p>0])).sum())) if np.isfinite(p).all() else None
def main():
    O.mkdir(exist_ok=False);shutil.copy(__file__,O/'source_snapshot.py');shutil.copy(H/'PROTOCOL.md',O/'PROTOCOL.md')
    url='https://raw.githubusercontent.com/leonardbereska/superposition-measurement/main/experiments/adversarial/sae.py'
    source=urllib.request.urlopen(url,timeout=60).read();(O/'published_sae.py').write_bytes(source)
    js(O/'source.json',dict(url=url,sha256=hashlib.sha256(source).hexdigest()))
    spec=importlib.util.spec_from_file_location('published_sae',O/'published_sae.py');u=importlib.util.module_from_spec(spec);spec.loader.exec_module(u)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    rng=np.random.default_rng(2026101401);probs=np.array([.02,.05,.1,.2,.4]);raw=rng.uniform(size=(12288,5))*(rng.random((12288,5))<probs)
    x=torch.from_numpy(raw[:8192].astype(np.float32));xt=torch.from_numpy(raw[8192:].astype(np.float32));np.savez_compressed(O/'data.npz',train=x.numpy(),test=xt.numpy(),probabilities=probs)
    q=probs/probs.sum();truth=float(np.exp(-(q*np.log(q)).sum()));rows=[];equivalence=[]
    conditions=[('l1_scaled',c,.1) for c in [.5,1,2,4]]+[('l1_penalty',1.,l) for l in [.2,.1,.05,.025]]+[('topk_prototype',c,0.) for c in [.5,1,2,4]]
    for seed in [2026101402,2026101403,2026101404]:
        for family,c,lam in conditions:
            key=f'{family}_c{c:g}_lambda{lam:g}_s{seed}';torch.manual_seed(seed);model=u.TiedSparseAutoencoder(5,20)
            opt=torch.optim.Adam(model.parameters(),lr=.001);gen=torch.Generator().manual_seed(seed+20);trace=[];start=time.monotonic()
            def forward(a):
                z=torch.relu(model.encoder(a))
                if family=='topk_prototype':
                    values,ix=z.topk(2,dim=-1);z=torch.zeros_like(z).scatter(-1,ix,values)
                return z,torch.nn.functional.linear(z,model.encoder.weight.T)
            for ep in range(150):
                order=torch.randperm(len(x),generator=gen);losses=[]
                for take in order.split(256):
                    inp=x[take]*c;opt.zero_grad();z,recon=forward(inp)
                    loss=torch.nn.functional.mse_loss(recon,inp)+lam*z.abs().mean();loss.backward();opt.step();losses.append(float(loss.detach()))
                trace.append(float(np.mean(losses)))
            with torch.inference_mode():
                z,recon=forward(xt*c);nse=float(((recon-xt*c)**2).mean()/((xt*c)**2).mean());fc=count(z.numpy())
                torch.save(model.state_dict(),O/f'{key}.pt');np.savez_compressed(O/f'{key}.npz',codes=z.numpy(),reconstruction=recon.numpy(),loss=np.array(trace))
                # Objective identity at mapped parameters, independent of optimization.
                if family=='l1_scaled':
                    base_bias=model.encoder.bias.detach().clone()/c;W=model.encoder.weight.detach();z0=torch.relu(xt@W.T+base_bias);r0=z0@W
                    l0=((r0-xt)**2).mean()+(lam/c)*z0.abs().mean();lc=((recon-xt*c)**2).mean()+lam*z.abs().mean()
                    rel=float(abs(lc-c*c*l0)/max(float(abs(lc)),1e-30));assert rel<1e-5;equivalence.append(dict(key=key,objective_relative_error=rel))
            row=dict(key=key,seed=seed,family=family,scale=c,lambda_=lam,effective_count=fc,normalized_test_mse=nse,last_epoch_loss=trace[-1],seconds=time.monotonic()-start,
                     final_loss_window_change=abs(np.mean(trace[-10:])-np.mean(trace[-20:-10])),active_atoms=int((z.numpy().sum(0)>0).sum()))
            rows.append(row);js(O/'partial_results.json',rows);print(json.dumps(row),flush=True)
    base=[r for r in rows if r['family']=='l1_scaled' and r['scale']==1]
    valid=all(r['normalized_test_mse']<=.1 and r['effective_count'] is not None and abs(r['effective_count']/truth-1)<=.2 for r in base)
    paired=[]
    for c in [.5,1,2,4]:
        ratios=[];diffs=[]
        for seed in [2026101402,2026101403,2026101404]:
            a=next(r for r in rows if r['seed']==seed and r['family']=='l1_scaled' and r['scale']==c);b=next(r for r in rows if r['seed']==seed and r['family']=='l1_penalty' and np.isclose(r['lambda_'],.1/c))
            ratios.append(a['effective_count']/b['effective_count']-1);diffs.append(a['normalized_test_mse']-b['normalized_test_mse'])
        paired.append(dict(scale=c,count_relative_differences=ratios,normalized_mse_differences=diffs))
    result=dict(truth_usage_weighted_effective_count=truth,literal_concept_count=5,heldout_latent_effective_count=count(xt.numpy()),baseline_validation_pass=valid,results=rows,objective_identity_checks=equivalence,
                paired_scale_penalty=paired,scope='Small orthogonal synthetic instrument pilot; no adversarial model, same-model published trend or real-network explanation tested. TopK is a prototype, not full original recipe.')
    js(O/'results.json',result)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),constrained_layout=True)
    for family,color,label in [('l1_scaled','tab:blue','Published tied L1 SAE'),('topk_prototype','tab:orange','TopK prototype')]:
        for metric,ax in [('effective_count',axes[0]),('normalized_test_mse',axes[1])]:
            vals=np.array([[next(r[metric] for r in rows if r['family']==family and r['seed']==seed and r['scale']==c) for c in [.5,1,2,4]] for seed in [2026101402,2026101403,2026101404]])
            for v in vals:ax.plot([.5,1,2,4],v,color=color,alpha=.25,lw=.8)
            ax.plot([.5,1,2,4],vals.mean(0),'-o',color=color,label=label)
    axes[0].axhline(truth,color='black',ls=':',label='Known latent usage count');axes[0].set(ylabel='SAE effective feature count',xlabel='Input scale (geometry unchanged)')
    axes[1].set(ylabel='Held-out MSE / input energy',xlabel='Input scale (geometry unchanged)');axes[0].legend(fontsize=8);axes[1].legend(fontsize=8)
    fig.suptitle(f'Instrument pilot: 5 orthogonal concepts; baseline count-validation gate = {valid}')
    fig.savefig(O/'scale_pilot.png',dpi=170);plt.close(fig);print('COMPLETE',valid,flush=True)
if __name__=='__main__':main()
