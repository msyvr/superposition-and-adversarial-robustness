# Layer3.1 TopK: saved-record secondary summary

AI-assisted local analysis, December 11, 2026. Author review pending.
This is a numeric summary, not an outcome classification or a refit decision.

The inputs are the 24 previously validated files at Hugging Face revision
`ce300d2851e4c0df193c7ae2fda400e0a78006b8`, representing twelve networks
(three runs at each training radius), two conditions and 144 TopK fits.
All use source `9214f82`, full 640,000 layer3.1 rows, an A100 80GB PCIe,
Torch 2.6.0+cu124, TF32 off, SAE seeds 1001/1002, and 50 epochs. The analysis
checks each file's saved hash and identity before reading its values.

Each plotted network score averages its two SAE seeds, then divides by the
same condition's mean score over the three epsilon-zero networks. The
existing decision.py helpers compute normalized OLS slope intervals on
12 networks, with ten residual degrees of freedom. A separate scipy route
checks the slope and t half-width. Delta is the slope of paired per-network
P minus G, not a difference of independent marginal intervals.

| k=16 summary | Estimate | 95% t interval |
| --- | ---: | --- |
| Standardized P slope | 10.19938 | [6.99497, 13.40378] |
| Rescaled G slope | 10.13814 | [6.98973, 13.28656] |
| Paired P−G slope | 0.06123 | [−0.34911, 0.47158] |

Rounded directly from the saved precision to two decimals, the standardized
interval is 10.20 [6.99, 13.40] and the rescaled interval is
10.14 [6.99, 13.29]. Do not round an already rounded interval again.

Mean endpoint error ratios are 1.323315 standardized and 1.320725 rescaled.
The paired interval including zero is not an equivalence finding. Results
for k=8 and32 are retained in summary.json, without favorable-k selection.

## Convergence qualification

The existing B2 epoch41-to50 formula gives k16 mean declines:

| Condition | epsilon0 | epsilon0.01 | epsilon0.02 | epsilon0.03 | Mean seed spread |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standardize | −0.000900 | 0.002358 | 0.003692 | 0.004636 | 0.000925 |
| Rescale | 0.012505 | 0.003831 | 0.004403 | 0.005438 | 0.001383 |

Eleven of144 fits have nonpositive late declines, including all six k16
standardized fits for the epsilon-zero networks. Training-loss diagnostics
are not convergence bounds or extrapolations of held-out reconstruction
error. No outcome is registered at these earlier stages; only the refit
decision under the existing reviewed late-decline rule remains open.
No automatic refit or outcome label is assigned; no new fits were run.

## Scope

These are secondary earlier-stage readout summaries. SAE seeds are not extra
training replicates; intervals condition on fitted values and baseline
normalization. They do not identify stored features, prove an effect of
feature-sharing geometry, isolate a training mechanism or validate Project1's
binary detection boundary. The plot uses one point per network and preserves
the original 12-network scope rather than silently extending to five runs.

The source script is `replay.py`; the figure script is
`plot.py`. The 24 small source records and their validation manifest are included.
Pins and raw data identities are recorded in summary.json. Run both scripts
from the repository root without a GPU, Hub token or network call. Owner-checked
claims are required before posting; no live Hub revalidation is performed by
these offline replay scripts. The task-scoped .gitattributes preserves exact
Hub JSON bytes across line-ending conventions; text source hashes are stated
with their declared convention in summary.json.

Independent AI review reproduced every CSV row, all nine interval summaries
and all six complete decline summaries directly from the source records,
without the replay helpers, within 1.1e-10. This is not human approval.
Both scripts and full Ruff pass. On the c5609ee-based checkout the full
repository suite passes: 622 passed, one skipped and eight subtests passed
in 232.02 seconds. No scientific core code, configuration, preregistration
or outcome label changed.
