"""Independent saved-logit audit and descriptive drift calculation. No training."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(__file__).parent; out=base/'outputs/within_network_v1'
r=json.loads((out/'results.json').read_text()); a=np.load(out/'logits.npz'); y=a['labels']
sel=np.load(out/'selection.npz'); ids=a['image_indices']; assert np.array_equal(ids,sel['evaluation_ids'])
assert not np.intersect1d(ids,sel['fit']).size
assert not np.intersect1d(sel['shared'],sel['selective']).size
assert len(sel['shared'])==len(sel['selective'])==64
active=sel['active']; order=active[np.lexsort((active,sel['purity'][active]))]
assert np.array_equal(order[:64],sel['shared']) and np.array_equal(order[-64:],sel['selective'])
errors={n:(a[n].argmax(-1)!=y[:,None,None]).mean(1) for n in ('shared','selective','full')}
for n,e in errors.items(): np.testing.assert_allclose(e.mean(0),r['errors'][n],atol=1e-12)
delta=errors['selective']-errors['shared']; rng=np.random.default_rng(20261025)
groups=np.stack([np.flatnonzero(y==c) for c in range(100)]); draws=[]
assert groups.shape==(100,45)
for _ in range(2000):
 idx=groups[np.arange(100)[:,None],rng.integers(0,45,(100,45))].reshape(-1)
 draws.append(delta[idx].mean(0))
draws=np.array(draws); np.testing.assert_allclose(draws,np.load(out/'bootstrap.npz')['draws'],atol=1e-12)
lo,hi=np.quantile(draws,[.025/4,1-.025/4],axis=0)
np.testing.assert_allclose(lo,r['simultaneous_lower'],atol=1e-12)
np.testing.assert_allclose(hi,r['simultaneous_upper'],atol=1e-12)
assert bool(lo[0]>0 and np.any(hi[1:]<0))==r['resolved_reversal']
diagnostics={}
for n in ('shared','selective','full'):
 v=a[n].astype(float); c=v[:,:,0]; d=v-c[:,:,None]; d-=d.mean(-1,keepdims=True)
 mu=d.mean(1,keepdims=True); spread=d-mu
 def err(z): return (z.argmax(-1)!=y[:,None,None]).mean((0,1)).tolist()
 energy=np.mean(d*d,axis=(0,1,3)); drift=np.mean(mu*mu,axis=(0,1,3)); fraction=np.divide(drift,energy,out=np.zeros_like(drift),where=energy>0)
 diagnostics[n]=dict(actual_error=err(v),drift_only_error=err(c[:,:,None]+mu),spread_only_error=err(c[:,:,None]+spread),
     drift_energy_fraction=fraction.tolist(),mean_estimated_from_same_eight_draws=True)
(out/'independent_verification.json').write_text(json.dumps(dict(saved_output_checks_passed=True,
    split_disjoint=True,selection_rule_verified=True,bootstrap_reproduced=True,diagnostics=diagnostics),indent=2),encoding='utf-8')
grid=np.array(r['grid']); point=delta.mean(0)*100
fig,ax=plt.subplots(1,2,figsize=(10,4))
for n,color in [('shared','tab:orange'),('selective','tab:blue')]:
 ax[0].plot(grid,np.array(r['errors'][n])*100,'o-',label=n+' units',color=color)
ax[0].set(xlabel='Raw Gaussian pixel-noise standard deviation',ylabel='Classification error (%)',title='Same NCL network; 64 units per subset'); ax[0].legend()
ax[1].errorbar(grid,point,yerr=np.stack([point-lo*100,hi*100-point]),fmt='o-',capsize=4)
ax[1].axhline(0,color='black',lw=1); ax[1].set(xlabel='Raw Gaussian pixel-noise standard deviation',ylabel='Selective minus shared error (points)',title='Positive favours shared; negative favours selective')
fig.tight_layout(); fig.savefig(out/'within_network_curve.png',dpi=180); plt.close(fig)
print(json.dumps(r,indent=2)); print('Independent saved-output audit passed; drift diagnostics saved.')
