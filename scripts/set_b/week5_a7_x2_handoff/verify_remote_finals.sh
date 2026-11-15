set -eu
ROOT=/scratch/idas3/iuha_set_b_20261101
export TMPDIR="$ROOT/tmp" HF_HOME="$ROOT/cache/huggingface" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/a7_x2_controls/torch-overlay-batch"
"$ROOT/runtime/bin/python" - <<'PY'
import datetime as dt
import hashlib
import json
import re
import subprocess
from pathlib import Path
import torch
from huggingface_hub import HfApi, hf_hub_download
r=Path('/scratch/idas3/iuha_set_b_20261101')
pin='485a9362e61b3ffc24b9f212a00f44df6d6eee6c'
assert subprocess.check_output(['git','-C',str(r/'repo'),'rev-parse','HEAD'],text=True).strip()==pin
a7=r/'a7_x2_controls'
repo='algoverse-iua/week2-c1-checkpoints'
token=(r/'hf_token').read_text(encoding='utf-8-sig').strip()
info=HfApi(token=token).model_info(repo,files_metadata=True)
files={f.rfilename:f for f in info.siblings}
jobs=json.loads((a7/'jobs.json').read_text())
assert set(jobs) == {'0.0:3', '0.0:4'}
records=[]
for key,job in jobs.items():
    e,i=key.split(':');prefix=f'set_b_ncsa_controls/cifar10_resnet18/batch128/eps_{e}/run_{i}'
    folder=a7/'work'/'runs'/prefix
    ck=torch.load(folder/'ckpt_epoch200.pt',map_location='cpu',weights_only=False)
    assert ck['epoch']==200 and ck['seed']==42+int(i) and ck['epsilon']==float(e)
    assert ck['batch_size']==128 and ck['per_epoch_adv_eval'] is False
    final=torch.load(folder/'model.pt',map_location='cpu',weights_only=False)
    state=next((final[k] for k in ('model_state_dict','model','state_dict') if k in final),None)
    if state is None:
        state=final
    assert state.keys()==ck['model'].keys(),list(final.keys())
    assert all(torch.equal(state[k],ck['model'][k]) for k in state),'Final model differs from epoch200'
    history=json.loads((folder/'history.json').read_text())
    lengths={k:len(v) for k,v in history.items()}
    assert all(lengths[k]==200 for k in ('train_loss','val_loss','val_acc','epoch_seconds')),lengths
    assert history==ck['history'],'Final history differs from checkpoint'
    hashes={}
    for name in ('ckpt_epoch200.pt','model.pt','history.json','run_info.json'):
        p=folder/name
        sha=hashlib.sha256(p.read_bytes()).hexdigest()
        meta=files[prefix+'/'+name]
        lfs=meta.lfs
        if lfs:
            remote=lfs.sha256 if hasattr(lfs,'sha256') else lfs['sha256']
            assert sha==remote,(key,name)
        else:
            downloaded=Path(hf_hub_download(repo,prefix+'/'+name,revision=info.sha,token=token))
            assert sha==hashlib.sha256(downloaded.read_bytes()).hexdigest(),(key,name)
        hashes[name]=sha
    local_log=(a7/'logs'/f'eps_{e}_run_{i}.log').read_text(errors='replace')
    log_name=f'{prefix}/eps_{e}_run_{i}.log'
    uploaded=Path(hf_hub_download(repo,log_name,revision=info.sha,token=token)).read_text(errors='replace')
    for log in (local_log,uploaded):
        assert set(map(int,re.findall(r'Epoch\s+(\d+)/200',log)))==set(range(1,201))
        assert 'Traceback (most recent call last)' not in log
    starts=[json.loads(line[5:]) for line in local_log.splitlines() if line.startswith('run: ')]
    assert starts and all(s['repo_commit']==pin and s['allow_tf32'] is False
                          and s['training_seed']==42+int(i) and s['n_epochs']==200
                          and s['batch_size']==128 and s['per_epoch_adv_eval'] is False for s in starts)
    status=json.loads((a7/f'run_status_{e}_{i}.json').read_text())
    assert status['returncode']==0 and status['final_checkpoint_present'] is True
    accounting=subprocess.check_output(['sacct','-D','-X','-j',str(job['job_id']),
        '--starttime','2026-11-02','--format=JobID,State,ExitCode,Elapsed,NodeList','-P'],text=True)
    assert '|COMPLETED|0:0|' in accounting
    records.append({'epsilon':float(e),'seed':42+int(i),'run_index':int(i),'job_id':job['job_id'],
        'epoch':200,'model_equals_epoch200':True,'history_lengths':lengths,
        'hf_final_model_path':prefix+'/model.pt','sha256':hashes,'all_hf_hashes_match':True,
        'complete_local_and_uploaded_logs':True,'process_starts':len(starts),
        'segment_gpus':[s['gpu'] for s in starts], 'accounting':accounting,
        'local_log_sha256':hashlib.sha256(local_log.encode()).hexdigest(),
        'uploaded_log_sha256':hashlib.sha256(uploaded.encode()).hexdigest(),
        'log_suffix_limit':'Local/uploaded log tails may differ as upload messages append; both include all200epochs'})
    del ck,final,state
print(json.dumps({'checked_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'hf_repo':repo,
    'hf_revision':info.sha,'kit_commit':pin,'verified_count':len(records),'runs':records},indent=2))
PY


