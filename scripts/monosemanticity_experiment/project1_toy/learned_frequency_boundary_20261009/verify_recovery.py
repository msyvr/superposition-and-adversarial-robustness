from pathlib import Path
import hashlib,json,itertools,time
import numpy as np
from scipy.special import ndtr
from scipy.optimize._numdiff import approx_derivative
import run
import recover
H=Path(__file__).resolve().parent;O=H/'recovery_v2'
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
mx=0.;replay=0.;positive_replay=0.;max_energy=0.;details=[]
for k,row in enumerate(rows):
    p=row['p'];model=np.load(O/f"{row['name']}.npz");mono=np.load(O/f'mono_p{p:.2f}.npz')
    draws=O/f'test_draws_p{p:.2f}.npz';assert draws.stat().st_mtime_ns>frozen['time_ns']
    D=np.load(draws);b=D['bits'];z=D['noise'];max_energy=max(max_energy,abs((model['W']**2).sum()-2),abs((mono['W']**2).sum()-2))
    for j,s in enumerate(G['sigma']):
        gap=independent(model,p,s)-independent(mono,p,s)
        mx=max(mx,abs(gap-G['theory'][k,j]))
        delta=simulate(model,b,z,s)-simulate(mono,b,z,s)
        discrepancy=max(abs(delta.mean()-G['simulation'][k,j]),abs(delta.std(ddof=1)/np.sqrt(len(b))-G['standard_error'][k,j]))
        replay=max(replay,discrepancy)
        if s>0:positive_replay=max(positive_replay,discrepancy)
    # Diagnose stationarity after post-hoc threshold calibration, without changing weights.
    x=model['parameters'].copy();x[10:]=model['thresholds']
    val,g=recover.objective(x,p);pg=g.copy()
    for q in range(5,10):
        if x[q]<=-12+1e-8 and pg[q]>0:pg[q]=0
        if x[q]>=12-1e-8 and pg[q]<0:pg[q]=0
    fd=approx_derivative(lambda a:recover.objective(a,p)[0],x).ravel()
    def clean_envelope(mod):
        lo=hi=mass=0.
        for bits in itertools.product([0,1],repeat=5):
            bb=np.array(bits);pr=np.prod(np.where(bb,p,1-p));hh=mod['W']@bb
            for ii in range(5):
                mode=mod['modes'][ii]
                if mode!=2:lo+=pr*(mode!=bb[ii]);hi+=pr*(mode!=bb[ii]);continue
                margin=(2*bb[ii]-1)*(mod['V'][:,ii]@hh-mod['thresholds'][ii])
                if abs(margin)<=1e-12:hi+=pr;mass+=pr
                elif margin<0:lo+=pr;hi+=pr
        return lo,hi,mass
    sl,sh,sm=clean_envelope(model);ml,mh,mm=clean_envelope(mono)
    details.append(dict(name=row['name'],post_calibration_projected_gradient=float(abs(pg).max()),post_calibration_stationary=bool(abs(pg).max()<=1e-5),gradient_fd_error=float(abs(fd-g).max()),prediction_risk_discrepancy=abs(val-independent(model,p,run.TRAIN)),clean_gap_envelope=[sl-mh,sh-ml],ambiguous_clean_mass=sm+mm))
    print(row['name'],'verified; calibrated gradient',abs(pg).max(),flush=True)
assert mx<1e-10,(mx,'formula')
assert positive_replay<1e-12,(positive_replay,'positive-noise simulation')
assert max_energy<1e-12
report=dict(status=('verified including zero-noise replay' if replay<1e-12 else 'positive-noise verified; zero-noise replay differs'),max_formula_difference=mx,max_raw_replay_difference=replay,max_positive_noise_replay_difference=positive_replay,max_energy_difference=max_energy,frozen_hashes_match=True,prediction_precedes_test_draws=True,post_calibration_checks=details,notes='Recovery is separate from the preserved v1. Zero-noise threshold ties can depend on floating-point multiplication order; 1e-12 margin envelopes diagnose sign robustness, not interval-arithmetic certification. Finite differences near piecewise boundaries are diagnostic. Calibration does not establish joint optimality. Original results and plots are unchanged.')
(O/'independent_verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps({k:v for k,v in report.items() if k!='post_calibration_checks'}),flush=True)
