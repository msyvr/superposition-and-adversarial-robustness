from pathlib import Path
import hashlib,json,itertools,time
import numpy as np
from scipy.special import ndtr
from scipy.optimize._numdiff import approx_derivative
import run
H=Path(__file__).resolve().parent;O=H/'run_v1'
rows=json.loads((O/'results.json').read_text());frozen=json.loads((O/'frozen.json').read_text())
for name,digest in frozen['hashes'].items():assert hashlib.sha256((O/name).read_bytes()).hexdigest()==digest
G=np.load(O/'evaluation.npz');pred=np.load(O/'prediction.npz');assert np.array_equal(G['theory'],pred['gaps'])
def independent(model,p,s):
    total=0.
    for bits in itertools.product([0,1],repeat=5):
        b=np.array(bits);prob=np.prod(np.where(b,p,1-p));h=model['W']@b
        for i in range(5):
            mode=model['modes'][i]
            if mode!=2:err=float(mode!=b[i])
            else:
                v=model['V'][:,i];mean=np.dot(v,h);t=model['thresholds'][i]
                if s==0:err=float((mean>t)!=b[i])
                elif b[i]:err=ndtr((t-mean)/(s*np.linalg.norm(v)))
                else:err=ndtr((mean-t)/(s*np.linalg.norm(v)))
            total+=prob*err
    return total
def simulate(model,b,z,s):
    h=b@model['W'].T+s*z;out=np.empty_like(b,dtype=bool)
    for i in range(5):
        mode=model['modes'][i]
        out[:,i]=(h@model['V'][:,i]>model['thresholds'][i]) if mode==2 else bool(mode)
    return (out!=b).sum(1)
mx=0.;replay=0.;max_energy=0.;details=[]
for k,row in enumerate(rows):
    p=row['p'];model=np.load(O/f"{row['name']}.npz");mono=np.load(O/f'mono_p{p:.2f}.npz')
    draws=O/f'test_draws_p{p:.2f}.npz';assert draws.stat().st_mtime_ns>frozen['time_ns']
    D=np.load(draws);b=D['bits'];z=D['noise'];max_energy=max(max_energy,abs((model['W']**2).sum()-2),abs((mono['W']**2).sum()-2))
    for j,s in enumerate(G['sigma']):
        gap=independent(model,p,s)-independent(mono,p,s)
        mx=max(mx,abs(gap-G['theory'][k,j]))
        delta=simulate(model,b,z,s)-simulate(mono,b,z,s)
        replay=max(replay,abs(delta.mean()-G['simulation'][k,j]),abs(delta.std(ddof=1)/np.sqrt(len(b))-G['standard_error'][k,j]))
    # Diagnose stationarity after post-hoc threshold calibration, without changing weights.
    x=model['parameters'].copy();x[10:]=model['thresholds']
    val,g=run.objective(x,p);pg=g.copy()
    for q in range(5,10):
        if x[q]<=-12+1e-8 and pg[q]>0:pg[q]=0
        if x[q]>=12-1e-8 and pg[q]<0:pg[q]=0
    fd=approx_derivative(lambda a:run.objective(a,p)[0],x).ravel()
    details.append(dict(name=row['name'],post_calibration_projected_gradient=float(abs(pg).max()),post_calibration_stationary=bool(abs(pg).max()<=1e-5),gradient_fd_error=float(abs(fd-g).max()),prediction_risk_discrepancy=abs(val-independent(model,p,run.TRAIN))))
    print(row['name'],'verified; calibrated gradient',abs(pg).max(),flush=True)
assert mx<1e-10,(mx,'formula')
assert replay<1e-12,(replay,'simulation')
assert max_energy<1e-12
report=dict(status='verified',max_formula_difference=mx,max_raw_replay_difference=replay,max_energy_difference=max_energy,frozen_hashes_match=True,prediction_precedes_test_draws=True,post_calibration_checks=details,notes='Finite differences near piecewise boundaries and narrow Gaussian gates are diagnostic; calibration does not establish joint optimality.')
(O/'independent_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='post_calibration_checks'}),flush=True)
