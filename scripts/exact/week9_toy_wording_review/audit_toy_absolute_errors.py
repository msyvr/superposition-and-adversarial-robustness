"""Expose saved absolute toy errors and independently check ratio arithmetic; no attack or fit."""
import csv
import dataclasses
import hashlib
import json
import math
import statistics
from pathlib import Path

from scipy import stats

from iuha.decision import welch_interval
from iuha.toy.outcomes import restart_means, weight_outcomes

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2]

# Refuse to audit different data or arithmetic under the same wording proposal.
PIN_MANIFEST = json.loads((HERE / 'source_pins.json').read_text())
for pin in PIN_MANIFEST['files']:
    actual = hashlib.sha256((SOURCE / pin['path']).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
    assert actual == pin['sha256_lf'], f"source pin mismatch: {pin['path']}"


def summary(values):
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = float(stats.t.ppf(.975, len(values) - 1) * sd / math.sqrt(len(values)))
    return {'mean': mean, 'sd': sd, 'low': mean - half, 'high': mean + half, 'df': len(values) - 1}


record = json.loads((SOURCE / 'scripts/toy/week3_b9/outcome_fpd.json').read_text())
kept = record['kept_sparsity_indices']
rows_by_arm = {}
sources = [{'path': name, 'sha256_lf': hashlib.sha256((SOURCE / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()}
           for name in ('scripts/toy/week3_b9/outcome_fpd.json', 'scripts/toy/week3_b9/outcome_interference.json',
                        'src/iuha/toy/outcomes.py', 'src/iuha/decision.py', 'uv.lock')]
table = []
arms = {}
for arm in ('standard', 'adversarial', 'penalty'):
    path = SOURCE / f'scripts/toy/week3_b8/readouts_{arm}.json'
    blob = path.read_bytes()
    data = json.loads(blob)
    rows = data['models']
    rows_by_arm[arm] = rows
    assert len(rows) == 300 and len({(r['sparsity_index'], r['restart']) for r in rows}) == 300
    baseline = {r['restart']: r['attacked_over_clean'] for r in rows if r['sparsity_index'] == 0}
    assert len(baseline) == 10
    for row in rows:
        assert row['clean_error'] > 0 and row['attacked_error'] >= 0
        assert math.isclose(row['attacked_over_clean'], row['attacked_error'] / row['clean_error'], rel_tol=1e-12)
        assert math.isclose(row['vulnerability'], row['attacked_over_clean'] / baseline[row['restart']], rel_tol=1e-12)
    fields = ('clean_error', 'attacked_error', 'attacked_over_clean', 'vulnerability')
    per_restart = {field: restart_means(rows, kept, field) for field in fields}
    per_restart['attack_increment'] = [a - c for a, c in zip(per_restart['attacked_error'], per_restart['clean_error'])]
    arms[arm] = {'restart_averages': per_restart, 'summaries': {field: summary(v) for field, v in per_restart.items()},
                 'sparsity_zero_ratio_summary': summary(list(baseline.values())),
                 'ratio_of_mean_absolute_errors': statistics.mean(per_restart['attacked_error']) / statistics.mean(per_restart['clean_error'])}
    for point in data['by_sparsity']:
        table.append({'arm': arm, 'sparsity_index': point['sparsity_index'], 'sparsity': point['sparsity'],
                      'included': point['sparsity_index'] in kept,
                      **{key: point[key] for field in fields for key in (field + '_mean', field + '_sd')}})
    sources.append({'path': path.relative_to(SOURCE).as_posix(), 'sha256_lf': hashlib.sha256(blob.replace(b'\r\n', b'\n')).hexdigest()})

replay = weight_outcomes(rows_by_arm, kept)
for name, result in replay.items():
    saved = json.loads((SOURCE / f'scripts/toy/week3_b9/outcome_{name}.json').read_text())['result']
    mine = dataclasses.asdict(result)
    assert mine['outcome'] == saved['outcome']
    for key, value in mine.items():
        if isinstance(value, dict):
            for field, x in value.items():
                assert math.isclose(x, saved[key][field], rel_tol=0, abs_tol=1e-10)

with (HERE / 'toy_absolute_errors_by_sparsity.csv').open('w', newline='', encoding='utf-8') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(table[0]))
    writer.writeheader()
    writer.writerows(table)
contrasts = {field: dataclasses.asdict(welch_interval(arms['adversarial']['restart_averages'][field],
                                                   arms['penalty']['restart_averages'][field]))
             for field in ('clean_error', 'attacked_error', 'attacked_over_clean', 'vulnerability', 'attack_increment')}
direction_by_sparsity = {}
for field in ('clean_error', 'attacked_error', 'attacked_over_clean', 'vulnerability'):
    differences = []
    for index in kept:
        a = next(row for row in table if row['arm'] == 'adversarial' and row['sparsity_index'] == index)
        b = next(row for row in table if row['arm'] == 'penalty' and row['sparsity_index'] == index)
        differences.append(a[field + '_mean'] - b[field + '_mean'])
    direction_by_sparsity[field] = {'adversarial_lower': sum(x < 0 for x in differences),
                                    'penalty_lower': sum(x > 0 for x in differences),
                                    'ties': sum(x == 0 for x in differences), 'differences': differences}
result = {'status': 'POST_REVIEW_REPORTING_AUDIT_FROM_SAVED_READOUTS', 'snapshot': PIN_MANIFEST['source_data_snapshot'], 'checked_repository_base': PIN_MANIFEST['checked_current_base'],
          'kept_sparsity_indices': kept, 'arms': arms, 'source_files': sources,
          'adversarial_minus_penalty_welch': contrasts, 'direction_counts_by_retained_sparsity': direction_by_sparsity,
          'all_900_ratio_readings_verified': True, 'weight_outcome_replay': 'both outcomes match; interval fields within1e-10',
          'attack': 'Saved one-step L2 attack at0.1 of batch mean input norm; no new evaluation attack',
          'limitations': ['Arm summaries average each restart across the original26 retained sparsities, then summarize across10 restarts.',
                         'Reported t intervals describe variability across restart averages; they do not establish equivalence between arms.',
                         'Mean of per-model ratios is distinct from ratio of mean errors; both are recorded.',
                         'Vulnerability further divides each arm/restart ratio by its own sparsity-zero ratio.',
                         'No stronger-attack or geometry-identity claim is established.'],
          'new_model_evaluations': 0, 'new_fits': 0}
(HERE / 'toy_absolute_errors.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
fpd = json.loads((SOURCE / 'scripts/toy/week3_b9/outcome_fpd.json').read_text())['result']
interference = json.loads((SOURCE / 'scripts/toy/week3_b9/outcome_interference.json').read_text())['result']
count_result = json.loads((SOURCE / 'scripts/toy/week3_b9/outcome_count.json').read_text())['result']
wording_evidence = {
    'fpd_adv_minus_standard': fpd['reproduction'],
    'interference_adv_minus_standard': interference['reproduction'],
    'fixed_energy_interference_adv_minus_penalty': interference['fixed_energy_adv_minus_pen'],
    'stored_count_adv_minus_penalty': interference['stored_count_adv_minus_pen'],
    'vulnerability_adversarial_minus_penalty': fpd['vulnerability_adv_minus_pen'],
    'vulnerability_penalty_minus_standard': fpd['vulnerability_pen_minus_std'],
    'count_adv_minus_standard': count_result['count_adv_minus_std'],
    'stored_count_adv_minus_standard': count_result['stored_count_adv_minus_std'],
    'absolute_attacked_error_means': {
        arm: arms[arm]['summaries']['attacked_error']['mean'] for arm in arms},
    'absolute_attacked_error_adversarial_minus_penalty': contrasts['attacked_error'],
    'scope': 'Exact values for author-reviewed proposed wording; not a diff against live manuscript; A2notreplayed',
}
(HERE / 'wording_evidence.json').write_text(json.dumps(wording_evidence, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
for arm, result in arms.items():
    print(arm, json.dumps(result['summaries']))
print('Adversarial minus penalty:', json.dumps(contrasts))
print('Per-sparsity directions:', json.dumps({k: {n: v for n, v in d.items() if n != 'differences'}
                                            for k, d in direction_by_sparsity.items()}))
print('900 saved ratio records checked; both registered weight outcomes reproduced.')
