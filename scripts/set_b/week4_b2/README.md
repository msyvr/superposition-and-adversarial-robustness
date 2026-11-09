# Week 4 B2: the second check of the primary at three runs

The week plan's B2: from C's committed per-model values, rerun decision.py from a clean checkout and confirm every
number in C's primary file (C4, PR #43). The primary enters the paper only once the two agree. Added November 5 and 6:
before TopK's outcome is read, each TopK fit's late decline by ε, then a 150-epoch refit of run 0's ε = 0 and
ε = 0.03 models.

## 1. The recheck: B2 and C4 agree

`b2_recheck.py` reads C's files through git at pinned commits: `c4_values_t4_ref.csv` and `c4_primary_t4_ref.json`
at #43's final head (`ee29c7a`, merged as `90ed4ef`), and `c1_values_t4_ref.csv` at #42's head (`2281ce8`), the
copy that carries the TopK columns. It reaches every number in C4's file three ways:

- **A.** C4's own input file through `decision.activation_outcome`, the recheck in C4's README.
- **B.** decision.py's inputs rebuilt from C1's values file, not through `c4_primary.py` (which reads C1's Hugging
  Face files), then decision.py.
- **C.** Route B's inputs, normalized in the script, with each slope and interval from `scipy.stats.linregress`
  instead of `decision.slope_interval`.

The count's adversarial-input norm ratio, which C4 reports beside the clean-input one, and its 12 per-model
adversarial norms go through the same three routes. A number in C4's file that no route reaches fails the recheck.

decision.py is byte-identical to its merge (`8187f7e`). All 21 checks pass (`b2_recheck_t4_ref.md`):

| Measure | R_P | R_G | Δ | Norm ratio | Outcome |
| --- | --- | --- | --- | --- | --- |
| count (raw vs rescale) | +157.876 [+129.722, +186.030] | +142.796 [+118.026, +167.565] | +15.080 [+11.076, +19.085] | 1.2508 | remains (share 0.096) |
| TopK error, k = 16 (standardize vs rescale) | +108.959 [+73.646, +144.272] | +92.514 [+56.444, +128.585] | +16.444 [+11.360, +21.528] | 1.2508 | not reproduced |

The per-model values, the conditions, the model list and the normalized values agree exactly. The slopes and interval
ends agree to one unit in the last place. numpy's dot products go through the machine's BLAS, and its summation order
depends on the machine. Against the exact rational slope, C4's Colab values and this Mac's (Accelerate) are each
within one unit in the last place, and neither is always the closer. C1's file is also consistent with itself (108
checks):

- each model's count is the mean of its clean and adversarial counts, and each of those is the mean of its two fits;
- the rescale's reference norm is the mean of the three ε = 0 models' clean norms;
- each model's scale is that reference over its own norm.

**November 9: rerun against C4 as merged.** The first run (November 7) read #43 at `2f4ef4f`, with 19 checks. C4
then added the count's adversarial-input norm ratio (1.2291), its per-model adversarial norms, and a note that
TopK's outcome waits on this task's convergence check (`ee29c7a`). No number already in the file changed. The
first version compared only the numbers it computed, so it would have passed without reaching the new ones. It
now reaches both by every route, exactly, and checks that every number in C4's file is reached.

## 2. The TopK fits' late decline by ε

`b2_topk_late_decline.py` reads C1's 24 `topk_<condition>.json` files from Hugging Face at a pinned revision
(`950de36`; the repository keeps receiving X2's checkpoints). For each fit it computes the relative decline of the
recorded training loss from epoch 41 to epoch 50, (loss at 41 − loss at 50) / loss at 41. Seed spread is the
per-model absolute difference between the two seeds' declines.

| Condition, k = 16 | ε = 0 | ε = 0.01 | ε = 0.02 | ε = 0.03 | Seed spread, mean (max) |
| --- | --- | --- | --- | --- | --- |
| standardize | 0.081 | 0.050 | 0.041 | 0.041 | 0.0024 (0.0096) |
| rescale | 0.059 | 0.045 | 0.035 | 0.034 | 0.0042 (0.0124) |

The decline differs by ε by far more than the spread between seeds: at k = 16 the range across ε is 17 times the
mean seed spread standardized, and 6 times rescaled. The same holds at k = 8 and k = 32 (`b2_topk_late_decline.md`).
The ε = 0 fits are the furthest from converged, as the stopping check suggested. By the week plan, this is posted
before TopK's outcome. `b2_topk_late_decline.png` plots each k = 16 fit's loss relative to its epoch-50 value.

Every file checks out:

- topk.py v2;
- all 50 epochs run;
- seeds 1001 and 1002;
- TF32 off;
- each k's error is the mean of its two seeds';
- the k = 16 errors equal C1's committed values.

## 3. The 150-epoch refit

`b2_topk_refit.py` refits run 0's ε = 0 (T4) and ε = 0.03 models at layer4.1:

- clean inputs;
- both conditions (standardize; rescale to the T4 trio's clean norm, 5.00653);
- both seeds (1001, 1002);
- k = 16, for 150 epochs, with topk.py v2's other settings at their defaults.

The models, images and activations come through C1's own code (`c1_measure.SetB`). Each fit is scored on every row
after every epoch, so one fit gives its error at epoch 50 and at epoch 150, on one platform.
`b2_topk_refit_report.py` writes the report (`b2_topk_refit.md`, `b2_topk_refit_summary.json`, `b2_topk_refit.png`).

The activations match C1's: the ε = 0 model's clean mean norm here is within 5e-9 of C1's, with the same image order
(fingerprint `a903dedb0eb5cfd3`) and the same 160,000 rows. Each fit's epoch-50 error is within 2.7 percent of C1's
50-epoch fit (A100); this run used Apple MPS and torch 2.14.1.

Each model's error is the mean of its two seeds. The ratio is the ε = 0.03 error over the ε = 0 error, the form the
primary's normalized slopes read.

| Condition | Epoch | ε = 0 | ε = 0.03 | Ratio | Difference |
| --- | --- | --- | --- | --- | --- |
| standardize | 50 | 0.02082 | 0.08964 | 4.306 | +0.06883 |
| standardize | 150 | 0.01508 | 0.07749 | 5.138 | +0.06241 |
| rescale | 50 | 0.01912 | 0.07345 | 3.842 | +0.05433 |
| rescale | 150 | 0.01411 | 0.06312 | 4.474 | +0.04901 |

**The rise changes, in the direction the late decline predicted.** From epoch 50 to 150, the ε = 0 error falls 27.6
percent standardized and 26.2 percent rescaled. The ε = 0.03 error falls 13.6 and 14.1 percent. The ratio grows
19.3 percent standardized and 16.5 percent rescaled. It grows steadily through every spike-free epoch reported:

| Condition | Epoch 50 | 75 | 100 | 140 | 150 |
| --- | --- | --- | --- | --- | --- |
| standardize | 4.306 | 4.668 | 4.874 | 5.069 | 5.138 |
| rescale | 3.842 | 4.101 | 4.311 | 4.623 | 4.474 |

The difference shrinks 9 to 10 percent, since both errors fall. The TopK error rises with ε at 150 epochs as at 50,
so the sign of R_P does not depend on the 50-epoch cap. In the normalized form, the 50-epoch fits understate the rise.

**Spikes at ε = 0.** All four ε = 0 fits have one episode in which the error roughly doubles and then recovers:

- standardized: from epoch 119 or 124;
- rescaled: from epoch 146 or 147.

During each, the dead latents jump from under 200 to about 1,700 to 1,850 of 4,096, and AuxK revives them within
four to six epochs. No ε = 0.03 fit has one, and none occurs before epoch 115, so C1's 50-epoch fits are clear of
them. The rescaled fits had just recovered at epoch 150 (by the report's 5 percent rule), which is why the rescale
ratio at 150 is below its value at 140. `b2_topk_refit.md` gives each episode.

## Running it

From the repository root. The recheck needs no GPU and no network:

```bash
git fetch origin pull/42/head pull/43/head
uv run python scripts/set_b/week4_b2/b2_recheck.py
HF_TOKEN=... uv run --with huggingface_hub --with matplotlib python scripts/set_b/week4_b2/b2_topk_late_decline.py
HF_TOKEN=... uv run --with torchvision --with nnsight --with huggingface_hub --with matplotlib \
    python scripts/set_b/week4_b2/b2_topk_refit.py --work <a folder outside the repository>
```

The refit runs on CUDA (TF32 off), Apple MPS or the CPU. On an M-series Mac each fit takes about 15 minutes. It saves
after every fit and skips finished fits on a rerun.

## Files

| File | What it is |
| --- | --- |
| `b2_recheck.py` | the recheck, routes A to C, and C1's consistency checks |
| `b2_recheck_t4_ref.json`, `.md` | every check, with the files read and their SHA-256 |
| `b2_topk_late_decline.py` | the late decline from C1's TopK files |
| `b2_topk_late_decline.json`, `.md`, `.png` | per fit and by ε, with the files read |
| `b2_topk_refit.py` | the 150-epoch refit |
| `b2_topk_refit_report.py` | its report |
| `b2_topk_refit.json` | every fit's per-epoch errors, losses and dead latents, and the platform |
| `b2_topk_refit_summary.json`, `b2_topk_refit.md`, `.png` | the rise at epochs 50 and 150, and the platform check |
