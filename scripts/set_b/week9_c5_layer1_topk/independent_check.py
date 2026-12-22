"""Direct least-squares replay from pinned layer1 records, independent of decision.py."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = HERE
manifest = json.loads((HERE/'validation_manifest.json').read_text())
summary = json.loads((OUT/'summary.json').read_text())
with (OUT/'per_model.csv').open() as f:
    csv_rows = list(csv.DictReader(f))
models = sorted(manifest['models'], key=lambda m: (float(m['epsilon']), m['run']))
x = np.array([float(m['epsilon']) for m in models])
design = np.column_stack([np.ones(len(x)), x])
inverse = np.linalg.inv(design.T @ design)
max_difference = 0.0
verified_rows = 0
late = []
for k in (8, 16, 32):
    normalized = {}
    for condition in ('standardize', 'rescale'):
        values = []
        for model in models:
            pin = model['conditions'][condition]
            path = HERE/'records'/pin['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest() == pin['sha256']
            record = json.loads(path.read_text())
            fits = [f for f in record['fits'] if f['k'] == k]
            value = sum(f['error'] for f in fits)/2
            row = next(r for r in csv_rows if float(r['epsilon']) == float(model['epsilon'])
                       and int(r['run']) == model['run'] and r['condition'] == condition and int(r['k']) == k)
            assert np.isclose(value, float(row['error']), rtol=1e-13, atol=1e-13)
            values.append(value)
            verified_rows += 1
            for fit in fits:
                losses = fit['fit']['epoch_losses']
                late.append((losses[40]-losses[49])/losses[40])
        y = np.array(values)
        y /= y[x == 0].mean()
        normalized[condition] = y
        for model, value in zip(models, y, strict=True):
            row = next(r for r in csv_rows if float(r['epsilon']) == float(model['epsilon'])
                       and int(r['run']) == model['run'] and r['condition'] == condition and int(r['k']) == k)
            assert np.isclose(value, float(row['normalized_error']), rtol=1e-13, atol=1e-13)
    for condition in ('standardize', 'rescale', 'paired_standardize_minus_rescale'):
        y = normalized[condition] if condition in normalized else normalized['standardize']-normalized['rescale']
        coefficients = inverse @ design.T @ y
        residual = y-design @ coefficients
        se = np.sqrt((residual @ residual)/10 * inverse[1, 1])
        direct = [coefficients[1], coefficients[1]-t.ppf(.975, 10)*se,
                  coefficients[1]+t.ppf(.975, 10)*se]
        saved = next(s for s in summary['summaries'] if s['k'] == k and s['condition'] == condition)['slope']
        diff = float(np.max(np.abs(np.array(direct)-[saved[z] for z in ('estimate', 'low', 'high')])))
        max_difference = max(max_difference, diff)
        assert diff < 1e-10
assert verified_rows == 72 and len(late) == 144
assert sum(d <= 0 for d in late) == summary['nonpositive_training_loss_declines']
result = {'source': 'Pinned raw files; explicit design-matrix least squares, residual t intervals',
          'verified_model_condition_k_rows': verified_rows, 'slope_interval_fields_checked': 27,
          'maximum_interval_field_absolute_difference': max_difference,
          'training_losses_checked_fits': len(late), 'nonpositive_late_declines': sum(d <= 0 for d in late),
          'outcome_assigned': False, 'new_fits': 0}
(OUT/'independent_arithmetic_check.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
