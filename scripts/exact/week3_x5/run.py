"""Evaluate the pre-existing X5 rule on c=1 artifacts only; never fit an SAE."""
import argparse
import datetime as dt
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import predict
import torch

from iuha.config import ROOT, load
from iuha.measures import count


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--artifacts', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise ValueError('Refusing to overwrite an existing result')
    cfg = load()['exact']['week3_x5']
    manifest_path = a.artifacts / 'p5_c1_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['seeds'] == cfg['sae_seeds']
    act_path = a.artifacts / 'activations_clean.pt'
    assert sha(act_path) == manifest['activations']['sha256']
    acts = torch.load(act_path, map_location='cpu', weights_only=True)['activations']
    assert list(acts.shape) == manifest['activations']['shape']
    rows = count.to_rows(acts).numpy()
    reports = []
    for item in manifest['autoencoders']:
        start = time.perf_counter()
        path = a.artifacts / f"seed_{item['seed']}.pt"
        assert sha(path) == item['sha256']
        state = torch.load(path, map_location='cpu', weights_only=True)
        assert set(state) == {'encoder.weight', 'encoder.bias'}
        weight, bias = state['encoder.weight'], state['encoder.bias']
        sae = count.TiedSAE(acts.shape[1], weight.shape[0])
        sae.load_state_dict(state)
        actual, _, alive = count.count_from_atom_totals(
            count.atom_totals(sae, acts, torch.device('cpu'))
        )
        if abs(actual - item['count']) > 0.001:
            raise ValueError('Independent baseline count does not reproduce supplied count')
        report = predict.predict_arrays(rows, weight.numpy(), bias.numpy(), cfg)
        report.update(seed=item['seed'], weights_sha256=item['sha256'],
                      supplied_count=item['count'], independently_recomputed_count=actual,
                      atoms_firing=alive, elapsed_seconds=time.perf_counter()-start)
        reports.append(report)
        print(json.dumps({'seed':item['seed'], 'actual_count':actual,
                          'approximate_count_at_c1':report['predictions'][1]['predicted_count'],
                          'baseline_gate_passed':report['baseline_gate_passed']}), flush=True)
        partial = a.out.with_suffix('.partial.json')
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_text(json.dumps(reports, indent=2, allow_nan=False)+'\n')
    means = [{'scale':c, 'mean_predicted_count':float(np.mean([
        r['predictions'][j]['predicted_count'] for r in reports]))}
        for j,c in enumerate(cfg['scales'])]
    passed = all(r['baseline_gate_passed'] for r in reports)
    result = {'created_utc':dt.datetime.now(dt.UTC).isoformat(),
              'status':'baseline_gate_passed_forecast_awaits_review' if passed else
                       'baseline_gate_failed_no_applicable_quantitative_forecast',
              'rule_precommitted_at':'8470b09', 'target_results_read':False,
              'hf_revision':json.loads((a.artifacts/'download_revision.json').read_text())['revision'],
              'manifest_sha256':sha(manifest_path), 'activation_sha256':sha(act_path),
              'code_sha256':{'predict.py':sha(Path(__file__).with_name('predict.py')),
                             'run.py':sha(__file__)},
              'execution_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__},
              'settings':cfg,'baseline_reports':reports,'mean_predictions':means,
              'limitation':'Exact orthogonal fixed-decoder law applied as an unvalidated diagonal-Gram approximation to an overcomplete tied SAE. Proposed tolerances require mentor review. A failed baseline gate is retained; no replacement predictor is selected.'}
    a.out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['status'], flush=True)


if __name__ == '__main__':
    main()
