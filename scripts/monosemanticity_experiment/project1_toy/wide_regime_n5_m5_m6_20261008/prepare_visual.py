from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[1]
old=ROOT/'project1_toy/visual_detection_boundary_20261008'
setup="""a=2*np.pi*np.arange(5)/5;pv=np.array([np.cos(a),np.sin(a)])
C=.25*np.eye(5)+.75*pv.T@pv;ev,U=np.linalg.eigh(C);V=(U*np.sqrt(ev))@U.T;pent=V*np.sqrt(2/5)
mono=np.sqrt(2/5)*np.eye(5)
modelspec=[('sharing',pent,V,np.full(5,np.sqrt(2/5)/2)),('mono',mono,np.eye(5),np.full(5,np.sqrt(2/5)/2))]"""
for seed in [20261030,20261031,20261032]:
    d=H/f'visual_seed_{seed}';d.mkdir(exist_ok=False)
    s=(old/'run.py').read_text()
    start=s.index('a=2*np.pi');end=s.index('\nrng=np.random.default_rng(20261029)',start)
    s=s[:start]+setup+s[end:]
    s=s.replace('ROOT=H.parents[1]','ROOT=H.parents[2]').replace('torch.nn.Linear(32,2)','torch.nn.Linear(32,5)').replace('reshape(-1,32,2)','reshape(-1,32,5)').replace('size=(128,32,16,2)','size=(128,32,16,5)')
    s=s.replace('torch.manual_seed(20261030)',f'torch.manual_seed({seed})').replace('manual_seed(20261035)',f'manual_seed({seed+5})')
    s=s.replace(" if name=='mono':e[:,:,2:]=B[None,:,2:]\n",'').replace("  if name=='mono':pred[:,:,:,2:]=False\n",'')
    s=s.replace("passed=complete and prediction['calibration_clean_gap']<0 and len(prediction['calibration_roots'])>0","prediction['training_window_change']={name:float(abs(np.mean([x['loss'] for x in h[-10:]])-np.mean([x['loss'] for x in h[-20:-10]]))) for name,h in history.items()}\npassed=complete and all(np.isfinite(x).all() for x in codes.values())")
    s=s.replace("abs(cross_mid-prediction['calibration_roots'][0]) if cross_mid is not None else None","abs(cross_mid-prediction['calibration_roots'][0]) if cross_mid is not None and prediction['calibration_roots'] else None")
    s=s.replace("success=bool(clean<0 and brackets and prediction_error<=.05)","prediction_curve_error=float(abs(mean-cp[:,6]).max())\nsuccess=bool(prediction_curve_error<=.03)")
    s=s.replace("abs(cross_mid-prediction['ideal_roots'][0]) if cross_mid is not None else None","abs(cross_mid-prediction['ideal_roots'][0]) if cross_mid is not None and prediction['ideal_roots'] else None")
    s=s.replace("result=dict(status='complete',","result=dict(status='complete',prediction_curve_max_error=prediction_curve_error,")
    s=s.replace('Controlled semi-synthetic visual bottleneck; imposed code targets and code noise, not natural monosemanticity or pixel corruption.','Wide-regime n5/m5 controlled visual bottleneck; full-rank overlapping vs all-concept orthogonal code; imposed targets, code noise only.')
    s=s.replace('Held-out image CNN: sharing minus mono detection error','n=5 m=5: overlapping minus all-concept mono error')
    (d/'run.py').write_text(s)
    (d/'PROTOCOL.md').write_text((H/'PROTOCOL.md').read_text()+f'\nThis pair: initialisation {seed}, batch-order {seed+5}.\n')
    v=(old/'verify.py').read_text();start=v.index(' alpha=');end=v.index('\n before_test',start)
    verification_setup=""" alpha=2*np.pi*np.arange(5)/5;pv=np.array([np.cos(alpha),np.sin(alpha)])
 C=.25*np.eye(5)+.75*pv.T@pv;ev,U=np.linalg.eigh(C);V=(U*np.sqrt(ev))@U.T;W=V*np.sqrt(2/5);mono=np.sqrt(2/5)*np.eye(5)
 specs=[('sharing',W,V,np.full(5,np.sqrt(2/5)/2)),('mono',mono,np.eye(5),np.full(5,np.sqrt(2/5)/2))]"""
    v=v[:start]+verification_setup+v[end:]
    v=v.replace("   if name=='mono':predic[...,2:]=False\n",'')
    v=v.replace("     if name=='mono' and j>=2:e[:,:,j]=B[None,:,j]\n     else:e[:,:,j]",'     e[:,:,j]')
    (d/'verify.py').write_text(v)
print('Prepared exactly three registered visual pairs.')
