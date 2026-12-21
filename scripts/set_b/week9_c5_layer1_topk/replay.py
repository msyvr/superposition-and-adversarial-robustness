"""Summarize validated saved layer1 TopK fits without classifying an outcome."""
import csv
import hashlib
import importlib.util
import json
import math
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy import stats

from iuha import decision

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = HERE
REPO = Path(os.environ.get("IUHA_REPLAY_REPO", ROOT))
OUT = HERE


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    manifest = json.loads((OLD / 'validation_manifest.json').read_text())
    assert manifest['all_twelve_validated'] and not manifest['needs_inspection']
    assert manifest['stage'] == 'layer1.1'
    assert manifest['hub_revision'] == '94d91faefad8529d46e858a2d27f7ab8b6855b22'
    diagnostic_source = REPO / 'scripts/set_b/week5_b2/b2_x2_late_decline.py'
    spec = importlib.util.spec_from_file_location('existing_b2', diagnostic_source)
    b2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b2)
    rows, declines, pins = [], [], []
    models = sorted(manifest['models'], key=lambda m: (float(m['epsilon']), m['run']))
    assert [(float(m['epsilon']), m['run']) for m in models] == [
        (e, r) for e in (0, .01, .02, .03) for r in range(3)]
    for model in models:
        assert model['validation'] == 'passed' and model['exit_code'] == '0:0'
        for condition in ('standardize', 'rescale'):
            pin = model['conditions'][condition]
            path = OLD / 'records' / pin['path']
            assert sha(path) == pin['sha256']
            record = json.loads(path.read_text())
            assert record['rows'] == 10240000 and record['stage'] == 'layer1.1'
            assert record['gpu'] == 'NVIDIA A100 80GB PCIe'
            assert record['torch'] == '2.6.0+cu124'
            assert not record['allow_tf32_matmul'] and not record['allow_tf32_cudnn']
            assert record['inputs'] == 'clean' and record['seeds'] == [1001, 1002]
            assert record['condition'] == condition
            assert record['group'] == model['group']
            assert float(record['epsilon']) == float(model['epsilon'])
            assert record['run'] == model['run']
            assert not record['topk_config']['stop_early']
            assert {(f['k'], f['seed']) for f in record['fits']} == {
                (k, s) for k in (8, 16, 32) for s in (1001, 1002)}
            pins.append({'path': pin['path'], 'sha256': pin['sha256']})
            for k in (8, 16, 32):
                fits = [f for f in record['fits'] if f['k'] == k]
                error = float(np.mean([f['error'] for f in fits]))
                assert math.isclose(error, record['error'][str(k)], rel_tol=1e-12)
                assert math.isclose(error, pin['error_by_k'][str(k)], rel_tol=1e-12)
                rows.append({'group': model['group'], 'epsilon': float(model['epsilon']),
                             'run': model['run'], 'condition': condition, 'k': k,
                             'error': error})
                for f in fits:
                    fit = f['fit']
                    assert fit['epochs_run'] == 50 and len(fit['epoch_losses']) == 50
                    assert not fit['stopped_early']
                    assert all(math.isfinite(x) and x > 0 for x in fit['epoch_losses'])
                    declines.append({'group': model['group'], 'epsilon': float(model['epsilon']),
                                     'run': model['run'], 'condition': condition, 'k': k,
                                     'seed': f['seed'],
                                     'late_decline': b2.late_decline(fit['epoch_losses'])})
    assert len(pins) == 24 and len(rows) == 72 and len(declines) == 144
    summaries = []
    for k in (8, 16, 32):
        x = np.array([float(m['epsilon']) for m in models])
        normalized = {}
        for condition in ('standardize', 'rescale'):
            selected = [r for r in rows if r['k'] == k and r['condition'] == condition]
            assert len(selected) == 12
            scores = np.array([r['error'] for r in selected])
            y = np.array(decision.normalize(scores, x))
            normalized[condition] = y
            interval = asdict(decision.slope_interval(x, y))
            independent = stats.linregress(x, y)
            # An independent route checks the slope and residual t half-width.
            half = stats.t.ppf(.975, 10) * independent.stderr
            assert np.allclose(list(interval.values())[:3],
                               [independent.slope, independent.slope-half,
                                independent.slope+half], rtol=1e-10, atol=1e-10)
            late = b2.summarize(declines, (0, 1, 2), condition, k)
            summaries.append({'k': k, 'condition': condition, 'slope': interval,
                              'epsilon_zero_score_mean': float(scores[x == 0].mean()),
                              'epsilon_003_score_mean': float(scores[x == .03].mean()),
                              'endpoint_ratio': float(scores[x == .03].mean()/scores[x == 0].mean()),
                              'late_decline': late})
            for row, value in zip(selected, y, strict=True):
                row['normalized_error'] = float(value)
        delta = asdict(decision.slope_interval(x, normalized['standardize'] - normalized['rescale']))
        summaries.append({'k': k, 'condition': 'paired_standardize_minus_rescale', 'slope': delta})
    result = {'scope': 'Secondary saved-data numeric summary; no outcome classification',
              'question': 'How does earlier-stage TopK respond across training radius?',
              'stage': 'layer1.1', 'hub_revision': manifest['hub_revision'],
              'execution_source_commit': manifest['source_commit'],
              'record_pins': pins, 'summary_source_sha256': sha(Path(__file__)),
              'decision_sha256_lf': hashlib.sha256((REPO/'src/iuha/decision.py').read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
              'late_decline_source_sha256_lf': hashlib.sha256(diagnostic_source.read_bytes().replace(b'\r\n', b'\n')).hexdigest(),
              'models': 12, 'fit_records': 24, 'fits': 144, 'summaries': summaries,
              'nonpositive_training_loss_declines': sum(f['late_decline'] <= 0 for f in declines),
              'outcome': None, 'refit_decision': 'Not assigned by this script',
              'limitations': ['Training-loss declines are not convergence proof.',
                              'No outcome is registered for this earlier stage; refit decision is not assigned.',
                              'SAE seeds are averaged within networks, not extra network replicates.',
                              'Intervals condition on fitted scores and epsilon-zero baseline normalization.',
                              'No new fit, causal mechanism or feature recovery is established.']}
    (OUT/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    with (OUT/'per_model.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n'); writer.writeheader(); writer.writerows(rows)
    print(json.dumps({'k16': [s for s in summaries if s['k'] == 16],
                      'nonpositive_declines': result['nonpositive_training_loss_declines']}, indent=2))


if __name__ == '__main__':
    main()
