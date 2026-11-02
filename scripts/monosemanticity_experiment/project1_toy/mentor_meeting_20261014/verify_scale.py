"""NumPy inference and metric replay independent of the SAE runner/class."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import json,hashlib
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
H=Path(__file__).resolve().parent;O=H/'scale_v1';r=json.loads((O/'results.json').read_text());data=np.load(O/'data.npz');x=data['test'];reports=[]
assert hashlib.sha256((O/'published_sae.py').read_bytes()).hexdigest()==json.loads((O/'source.json').read_text())['sha256']
def fc(z):
    m=np.abs(z).mean(0);p=m/m.sum();p=p[p>0];return float(np.exp(-(p*np.log(p)).sum()))
for row in r['results']:
    a=np.load(O/f"{row['key']}.npz");sd=torch.load(O/f"{row['key']}.pt",weights_only=True);W=sd['encoder.weight'].numpy();b=sd['encoder.bias'].numpy()
    inp=x*row['scale'];z=np.maximum(inp@W.T+b,0)
    if row['family']=='topk_prototype':
        idx=np.argpartition(z,-2,axis=1)[:,-2:];zz=np.zeros_like(z);np.put_along_axis(zz,idx,np.take_along_axis(z,idx,axis=1),axis=1);z=zz
    recon=z@W;ce=float(abs(z-a['codes']).max());re=float(abs(recon-a['reconstruction']).max());assert ce<1e-5 and re<1e-5
    nse=float(((recon-inp)**2).mean()/(inp**2).mean());count=fc(z)
    assert abs(nse-row['normalized_test_mse'])<1e-6 and abs(count-row['effective_count'])<1e-4
    assert len(a['loss'])==150 and np.isfinite(a['loss']).all()
    reports.append(dict(key=row['key'],max_code_error=ce,max_reconstruction_error=re,normalized_mse=nse,effective_count=count))
truth=fc(data['probabilities'][None,:]);assert abs(truth-r['truth_usage_weighted_effective_count'])<1e-12
base=[x for x in r['results'] if x['family']=='l1_scaled' and x['scale']==1]
gate=all(x['normalized_test_mse']<=.1 and abs(x['effective_count']/truth-1)<=.2 for x in base);assert gate==r['baseline_validation_pass']
scaled={c:[x for x in r['results'] if x['family']=='l1_scaled' and x['scale']==c] for c in [.5,1,2,4]}
increase=np.mean([x['effective_count'] for x in scaled[4]])/np.mean([x['effective_count'] for x in scaled[1]])-1
failed=[(p['scale'],i) for p in r['paired_scale_penalty'] for i,v in enumerate(p['count_relative_differences']) if abs(v)>.05]
report=dict(status='verified',models=len(reports),source_hash=True,numpy_replay=reports,baseline_gate=gate,l1_mean_count_scale4_relative_increase=float(increase),scale_penalty_5percent_failures=failed)
(O/'verification.json').write_text(json.dumps(report,indent=2))
# The two panels show the actual proposed instruments: L1 effective count,
# and normalized TopK reconstruction. TopK entropy is only an archived diagnostic.
fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),constrained_layout=True)
for ax,family,metric,color in [(axes[0],'l1_scaled','effective_count','tab:blue'),(axes[1],'topk_prototype','normalized_test_mse','tab:orange')]:
    vals=np.array([[next(x[metric] for x in r['results'] if x['family']==family and x['seed']==seed and x['scale']==c) for c in [.5,1,2,4]] for seed in [2026101402,2026101403,2026101404]])
    for v in vals:ax.plot([.5,1,2,4],v,color=color,alpha=.3,lw=.8)
    ax.plot([.5,1,2,4],vals.mean(0),'-o',color=color,label='Mean of 3 paired seeds');ax.set_xlabel('Input scale; same underlying data and geometry');ax.legend(fontsize=8)
axes[0].axhline(truth,color='black',ls=':',label='Known latent effective count');axes[0].set(title='Published tied L1 SAE: effective count',ylabel='Effective feature count');axes[0].legend(fontsize=8)
axes[1].set(title='Prototype TopK SAE: normalized reconstruction',ylabel='Held-out MSE / input energy')
fig.suptitle('Scale pilot; lines for individual seeds. No adversarial networks tested.',fontsize=11)
fig.savefig(O/'scale_pilot_measures.png',dpi=170);plt.close(fig)
print(json.dumps(dict(models=report['models'],gate=gate,increase=increase,failed=failed),indent=2))
