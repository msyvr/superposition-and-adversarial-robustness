"""Plot saved earlier-stage TopK scores; no outcome or convergence claim."""
import csv
import json
import os
from pathlib import Path

import matplotlib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'tmp/matplotlib'))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': 10})
out = HERE
result = json.loads((out/'summary.json').read_text())
with (out/'per_model.csv').open() as file:
    rows = list(csv.DictReader(file))
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
for ax, condition, color in zip(axes, ('standardize', 'rescale'), ('#1665b5', '#be5b11'), strict=True):
    selected = [r for r in rows if int(r['k']) == 16 and r['condition'] == condition]
    x = np.array([float(r['epsilon']) for r in selected])
    y = np.array([float(r['normalized_error']) for r in selected])
    for run, marker in enumerate(('o', 's', '^')):
        ids = [i for i, row in enumerate(selected) if int(row['run']) == run]
        ax.scatter(x[ids], y[ids], color=color, marker=marker, s=35, label=f'Network run {run}')
    s = next(s for s in result['summaries'] if s['k'] == 16 and s['condition'] == condition)
    slope = s['slope']
    xx = np.array([0, .03])
    ax.plot(xx, y.mean()+slope['estimate']*(xx-x.mean()), color=color, ls='--', lw=1.2)
    ax.axhline(1, color='.75', lw=.7)
    ax.set_title('Standardized (P)' if condition == 'standardize' else 'Globally rescaled (G)')
    ax.set_xlabel(r'Network training radius $\epsilon$ ($\ell_\infty$)')
    ax.set_xticks([0, .01, .02, .03])
    ax.text(.20, .96, f"Slope {slope['estimate']:.2f}\n95% t interval [{slope['low']:.2f}, {slope['high']:.2f}]",
            transform=ax.transAxes, va='top', fontsize=9)
    ax.grid(alpha=.16)
axes[0].set_ylabel(r'TopK error / own-condition $\epsilon=0$ network mean')
handles, labels = axes[1].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc='lower center', bbox_to_anchor=(.5, .12), ncol=3, fontsize=8)
fig.suptitle(f"{result['stage'].capitalize()} TopK k=16: saved full-row measurements")
fig.text(.5, .025, 'Each point averages two SAE seeds for one network; three network runs per radius.\n'
         'No registered outcome at this stage; refit decision unassigned; intervals condition on fits and baseline.',
         ha='center', fontsize=8)
fig.tight_layout(rect=[0, .23, 1, .94])
fig.savefig(out/'topk_layer1.png', dpi=160)
fig.savefig(out/'topk_layer1.pdf')
plt.close(fig)
