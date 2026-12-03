# A7 controls: offline mean-energy-share diagnostic

The mean-energy increase from training epsilon 0 to 0.01 persists when the five
NCSA standard controls replace the five T4 standard controls. All fifteen saved
C1 records were **measured on an A100**, with TF32 off; T4/NCSA in the figure
describe training platforms. This is descriptive evidence against the simple
baseline-platform-step explanation, not a causal GPU effect or a mechanism for
the count increase.

| Training condition | Five-model mean fraction |
| --- | ---: |
| Standard, T4-trained | 0.28750 |
| Standard, NCSA-trained | 0.29005 |
| Epsilon 0.01, NCSA-trained | 0.46537 |

The adversarial-minus-NCSA gap is **0.17532 in fraction units, or 17.53
percentage points**; this is not a relative percent change. Values are rounded
once to five decimals. The older A5 display `0.288` was a three-decimal
approximation, not an exact group identity.

The three-control calculation was already completed on November 7, with means
0.291919 (NCSA), 0.289843 (T4), and 0.463943 (epsilon 0.01). Its unchanged saved
report is `prior_three_controls.json`. The present December 3 extension uses five
models per group and existing A100 C1 summaries only. It adds no fits, model
inference, activations, or new attack draws.

## Statistic and provenance

For each clean/adversarial slot, compute
`sum(mu**2) / sum(mu**2 + std**2)` across 512 channels. C1's `channel_stats`
uses float64 sums over 160,000 rows and the population variance
`max(E[x**2] - mu**2, 0)`. No sample-variance correction is needed. All these
records have positive standard deviations. Zero or nonfinite total energy is
rejected. Each model's value is the arithmetic mean of its two **fractions**,
not a fraction pooled across clean/adversarial energies. For epsilon 0, clean
also fills the adversarial slot. Models receive equal weight in group means.

`manifest.json` pins the Hub revision, exact paths, original Hub byte hashes,
LF-normalized input hashes, and model LFS SHA-256 metadata. It also records
the image fingerprint and measurement platform. JSON files contain only channel
summary moments, not raw activations. The weights were **not downloaded or
rehashed** in this extension; model hashes come from pinned Hub LFS metadata.
The source implementation is `src/iuha/measures/count.py:141-155` at the base
commit recorded in the manifest; C1's exporter calls that population-statistic
function. The package itself does not import Torch.

Text integrity uses UTF-8 with CRLF/CR normalized to LF, including the existing
terminal newline, so checkout line-ending conversion cannot break replay.
Original Hub byte hashes are retained as provenance and are not compared with
line-ending-converted checkout bytes. Replay checks the published numerical
table with absolute tolerance `1e-12`, allowing ordinary floating-point summation
roundoff on the same serialized doubles; it is not an experimental tolerance.

## Offline replay

From the repository root, using Python 3.11 or newer:

```sh
python scripts/exact/week5_a5/a7_controls/replay.py --output-dir PATH_TO_NEW_OUTPUT
python scripts/exact/week5_a5/a7_controls/replay.py --output-dir PATH_TO_NEW_OUTPUT --a5-reference scripts/exact/week5_a5/results_20/mean_removed_counts.json
python scripts/exact/week5_a5/a7_controls/plot_controls.py --output-dir PATH_TO_NEW_OUTPUT
```

Replay needs only the Python standard library. Plotting additionally needs
Matplotlib; it reads the same verified records, not the figure. No command uses
the network, a Hub token, model weights, or absolute research-workspace paths.
Set `MPLCONFIGDIR` and temporary/cache directories to the intended work disk.

![Saved-statistic diagnostic](mean_energy_controls.png)

Each dot is one model and each bar is the five-model mean; the vertical axis
starts at zero. Colors identify training seeds. All measurements used the
A100/TF32-off C1 pipeline, the same image fingerprint, layer4.1 and 160,000
rows. No confidence intervals or causal platform interpretation are claimed.

The optional A5 comparison yields maximum absolute differences of about
`1.60e-8` for T4 and `1.30e-5` for adversarial records. A5 regenerated its
activations and PGD on an RTX 3050, so this is not bitwise replay of those
attacked samples. The old three NCSA shares agree within `1.65e-8`.

These are five fixed seeds and one image set. Summary moments cannot reconstruct
covariance orientation or establish why the fitted count rises. The fixed
population-statistic functional is reproduced; raw activation moments before
any variance clamp cannot be recovered from saved standard deviations alone.
