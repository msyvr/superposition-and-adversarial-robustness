"""Post-outcome, descriptive. Reads GPT's saved gate_diagnostic logits (500 validation images,
32 Gaussian draws, sigma=.04). Splits the noise-induced logit change into a per-image
deterministic drift (mean over draws) and the random spread around it, and asks which one
carries the error increase. No new forwards; no test images."""
import numpy as np, json
from pathlib import Path
src=Path(__file__).resolve().parents[2]/'project1_toy/real_projected_ncl_20261008/outputs/gate_diagnostic_v1'
out={}
for m in ['CL','NCL']:
    a=np.load(src/(m+'_logits.npz')); y=a['labels']; c=a['clean_logits'].astype(float); x=a['actual_logits'].astype(float)
    d=x-c; d-=d.mean(-1,keepdims=True); mu=d.mean(1,keepdims=True)
    err=lambda L:float((L.argmax(-1)!=y[:,None]).mean())
    out[m]=dict(clean=err(c),actual=err(x),affine=err(a['full_affine_logits'].astype(float)),
        drift_only=err(c+np.broadcast_to(mu,c.shape)),spread_only=err(c+(d-mu)),
        drift_energy_fraction=float((mu**2).mean()/(d**2).mean()))
print(json.dumps(out,indent=2)); (Path(__file__).parent/'drift_vs_spread.json').write_text(json.dumps(out,indent=2))
