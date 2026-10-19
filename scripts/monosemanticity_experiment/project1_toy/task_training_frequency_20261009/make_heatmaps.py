"""Frequency-shift plots from frozen models and saved held-out losses; no training."""
from pathlib import Path
import hashlib,itertools,json
import numpy as np
from scipy.special import ndtr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
H=Path(__file__).resolve().parent;O=H/'run_v1';OUT=H/'frequency_shift_heatmaps_20261011';OUT.mkdir(exist_ok=False)
B=np.array(list(itertools.product([0.,1.],repeat=5)));P=np.arange(2,33)*.025
W=P[None,:]**B.sum(1)[:,None]*(1-P[None,:])**(5-B.sum(1)[:,None])
d=np.load(O/'test_results.npz');S=d['sigma'];F=d['p_train'];pred=np.load(O/'prediction.npz')
mc=d['state_background_gap'].mean(2)@W;cal=[];aff=[];checks=[]
for j,p in enumerate(F):
    curves=[]
    for kind in ['calibration','affine']:
        risks={}
        for name in ['shared','mono']:
            tag=f'p{p:.2f}_{name}';sp=dict(np.load(O/f'{tag}_spec.npz'))
            c=np.load(O/f'{tag}_development_codes.npz')['calibration'] if kind=='calibration' else np.load(O/f'{tag}_affine.npz')['codes']
            margin=c@sp['V']-sp['thresholds'];norm=np.linalg.norm(sp['V'],axis=0);norm[norm==0]=1
            rows=[]
            for sigma in S:
                e=ndtr(-(2*B[None,:,:]-1)*margin/(sigma*norm))
                e[...,sp['modes']==0]=B[None,:,sp['modes']==0]
                rows.append(e.sum(-1).mean(0))
            risks[name]=np.array(rows)@W
        curves.append(risks['shared']-risks['mono'])
    cal.append(curves[0]);aff.append(curves[1]);k=np.flatnonzero(np.isclose(P,p))[0]
    errors=[float(abs(mc[j,:,k]-d['simulation_gap'][j]).max()),float(abs(curves[0][:,k]-pred['calibration_gap'][j]).max()),float(abs(curves[1][:,k]-pred['affine_gap'][j]).max())]
    assert max(errors)<1e-14
    checks.append(dict(p_train=float(p),matched_slice_max_errors=errors))
cal=np.array(cal);aff=np.array(aff)
np.savez_compressed(OUT/'heatmap_values.npz',p_eval=P,p_train=F,sigma=S,simulation_gap=mc,calibration_gap=cal,affine_gap=aff)
def draw(ax,j):
    im=ax.pcolormesh(P,S,mc[j],cmap='RdBu_r',vmin=-1,vmax=1,shading='auto')
    ax.contour(P,S,cal[j],levels=[0],colors='black',linewidths=1.8)
    ax.contour(P,S,aff[j],levels=[0],colors='green',linestyles='--',linewidths=1.5)
    ax.axvline(F[j],color='gray',ls=':',lw=1.3)
    ax.set(title=rf'CNN pair trained at $p_{{\rm train}}={F[j]:.2f}$',xlabel=r'Evaluation frequency $p_{\rm eval}$',ylabel=r'Bottleneck noise $\sigma$')
    return im
handles=[Line2D([0],[0],color='black',label='Calibration equality'),Line2D([0],[0],color='green',ls='--',label='Additive approximation equality'),Line2D([0],[0],color='gray',ls=':',label='Matched training/evaluation frequency')]
fig,axes=plt.subplots(1,3,figsize=(14,5),constrained_layout=True)
for j,ax in enumerate(axes):im=draw(ax,j)
fig.colorbar(im,ax=axes,label='Shared minus mono expected concept errors')
fig.legend(handles=handles,loc='outside lower center',ncol=3,fontsize=9)
fig.suptitle('Frozen-model frequency shifts: five concepts, two code dimensions; all concepts share evaluation frequency',fontsize=11)
fig.savefig(OUT/'three_training_frequency_heatmaps.png',dpi=170);plt.close(fig)
for j,p in enumerate(F):
    fig,ax=plt.subplots(figsize=(7.5,6),constrained_layout=True);im=draw(ax,j);fig.colorbar(im,ax=ax,label='Shared minus mono expected concept errors');ax.legend(handles=handles,fontsize=8,loc='upper right')
    fig.savefig(OUT/f'heatmap_trained_p{p:.2f}.png',dpi=170);plt.close(fig)
report=dict(question='How do three frozen CNN pairs behave under evaluation-frequency shifts?',test='Reweight archived 32-state losses and independently recalculate Gaussian calibration curves; no new inference/training/noise draws.',checks=checks,
    limits='Post hoc displays from existing held-out data; original success criteria applied only to matched-frequency slices. No dense training sweep, mixed p_i, new replication, pixel noise or causal monosemanticity result.',
    source_hashes={n:hashlib.sha256((O/n).read_bytes()).hexdigest() for n in ['test_results.npz','prediction.npz']})
(OUT/'verification.json').write_text(json.dumps(report,indent=2))
(OUT/'README.md').write_text('''# Three CNN training-frequency heatmaps

Analysis question: show evaluation-frequency/noise boundaries for each existing trained model pair. Link to Project 1: unchanged conditional-state risk calculation. Smallest test: reweight all 32 saved states, without training or changing heads/thresholds. Stop after these displays; extend only if a separate experiment is requested.

Panels train at .10/.20/.40 respectively. Each horizontal axis sweeps p_eval for one frozen pair, NOT p_train. All five concepts share p_eval independently. Gray dotted line marks p_eval=p_train. Vertical axis is Gaussian code noise. Blue favors sharing; red favors mono. Black is calibration-margins equality; green is the training-only additive approximation, including its known .20 failure. Common color limits ±1; saturation is display clipping only.

Raw colors use archived state/background error counts averaged over backgrounds, then weighted by each Bernoulli state probability. Curves use fixed calibration codes or training affine codes; no test tuning. These new full-frequency plots are post hoc analyses, not newly preregistered predictions or new experiments. Matched slices reproduce archived arrays within 1e-14. All original records are untouched. At evaluation p>.5, the absent-output mono comparator is not the best prior constant.

Reproduce: run make_heatmaps.py through run_with_workspace_storage.ps1; it refuses to overwrite this output folder. Files: per-model PNGs, combined PNG, heatmap_values.npz and verification.json. No extra experiments are indicated by these figures.
''',encoding='utf8')
print(json.dumps(report,indent=2))
