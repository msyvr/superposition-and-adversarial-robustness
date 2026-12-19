"""Raw-record normal-equation OLS check, independent of decision/saved CSV."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
manifest = json.loads((HERE / 'validation_manifest.json').read_text())
summary = json.loads((HERE / 'summary.json').read_text())
models = sorted(manifest['models'], key=lambda m: (m['epsilon'], m['run']))
x = np.array([m['epsilon'] for m in models])
design = np.column_stack([np.ones(12), x])
checks = []
for k in (8, 16, 32):
    normalized = {}
    for condition in ('standardize', 'rescale'):
        scores = []
        for model in models:
            record = json.loads((HERE / 'records' / model['conditions'][condition]['path']).read_bytes())
            scores.append(sum(f['error'] for f in record['fits'] if f['k'] == k) / 2)
        values = np.array(scores)
        normalized[condition] = values / values[x == 0].mean()
    normalized['paired_standardize_minus_rescale'] = normalized['standardize'] - normalized['rescale']
    for condition, y in normalized.items():
        beta = np.linalg.solve(design.T @ design, design.T @ y)
        residual = y - design @ beta
        covariance = (residual @ residual / 10) * np.linalg.inv(design.T @ design)
        half = t.ppf(.975, 10) * np.sqrt(covariance[1, 1])
        expected = [beta[1], beta[1] - half, beta[1] + half]
        actual = next(s['slope'] for s in summary['summaries'] if s['k'] == k and s['condition'] == condition)
        gap = max(abs(value - actual[key]) for value, key in zip(expected, ('estimate', 'low', 'high'), strict=True))
        assert gap < 1e-9
        checks.append({'k': k, 'condition': condition, 'independent_slope_interval': expected, 'max_difference': gap})
result = {'route': 'raw per-seederrors -> withinmodelmean -> ownzeronormalization -> normal-equationOLS -> residualtcovariance',
          'checks': checks, 'max_difference': max(c['max_difference'] for c in checks)}
(HERE / 'independent_arithmetic.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'checks': len(checks), 'max_difference': result['max_difference']}))
