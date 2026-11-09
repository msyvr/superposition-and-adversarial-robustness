"""Plot the X5 applicability check and unvalidated numerical curve."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent

def main():
    data = json.loads((HERE / 'forecast.json').read_text())
    rows = data['baseline_reports']
    actual = np.array([r['independently_recomputed_count'] for r in rows])
    predicted = np.array([r['predictions'][1]['predicted_count'] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1), constrained_layout=True)
    x = np.arange(len(rows))
    axes[0].bar(x - .18, actual, .36, label='Replayed c=1 SAE count', color='#324b65')
    axes[0].bar(x + .18, predicted, .36, label='Diagonal-Gram approximation', color='#e2a65a')
    axes[0].errorbar(x - .18, actual, yerr=.05 * actual, fmt='none', color='black', capsize=3, label='5% applicability tolerance')
    for j, row in enumerate(rows):
        axes[0].text(j, max(actual[j], predicted[j]) + 4, 'pass' if row['baseline_gate_passed'] else 'FAIL', ha='center', fontsize=9)
    axes[0].set(xticks=x, xticklabels=[r['seed'] for r in rows], xlabel='SAE seed', ylabel='Effective count', ylim=(0, 68), title='Baseline applicability: 2 of 5 fail')
    axes[0].legend(fontsize=7, loc='lower left')
    c = [p['scale'] for p in rows[0]['predictions']]
    for row in rows:
        axes[1].plot(c, [p['predicted_count'] for p in row['predictions']], color='0.75', lw=1)
    axes[1].plot(c, [p['mean_predicted_count'] for p in data['mean_predictions']], '-o', color='#286b9c', label='Approximation mean (not validated)')
    axes[1].plot([1], [actual.mean()], 'ks', label='Replayed c=1 mean')
    axes[1].set_xscale('log', base=2)
    axes[1].set(xticks=c, xticklabels=['0.5','1','2','4'], xlabel='Activation scale c', ylabel='Effective count', title='No other-scale results were read')
    axes[1].legend(fontsize=8)
    fig.savefig(HERE / 'baseline_and_predictions.png', dpi=180)
    plt.close(fig)

if __name__ == '__main__':
    main()
