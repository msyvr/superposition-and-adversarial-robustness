# Preregistration

**Superposition and Robustness Under Controlled Scale**

## Status and how to fill this file

Outline drafted by the mentor on October 18, 2026 from the research proposal (`proposal-v1`, as of October 18). The team fills every **TO FILL** slot before the freeze, and Indranil commits the result on `main` by the end of Friday, October 30, anywhere on earth (23:59 UTC−12; moved from Wednesday, October 28 by Monica’s October 28 Slack update; meeting postponed to Sunday, November 1). That commit is the freeze: its timestamp is the evidence of what was registered and when.

- The copied sections below are the proposal's text, quoted. Do not edit them here. If one needs to change, raise it with the mentor before the freeze; the proposal changes first, and the copy here is updated to match.
- Each slot names its owner. Write the value, where it came from, and the commit or file that holds the evidence.
- Search this file for "TO FILL" before committing; none may remain.
- After the freeze, this file is not to be edited. Additions, such as the extension's predictions (due Sunday, November 22), go in dated sections under "Changes after the freeze".

## 1. The research question

Under which perturbation model, resource convention, and measure does superposition reduce robustness, and does that analysis explain why adversarial-training studies disagree? Operationally: for each published measure, whether its response to adversarial training is reproduced, and whether that response remains under a control that changes scale without changing geometry.

## 2. Terms

Copied from the proposal (Methods, "The terms").

- **Code and Gram matrix.** In the toy, the hidden activation is h = Wx, where column w_i of W stores feature i. The Gram matrix G = WᵀW holds each feature's squared norm on its diagonal and the overlaps between features off it.
- **Features per dimension (FPD).** ‖W‖²_F divided by the hidden width m. Gorton and Lewis's Equation 1 prints the input count in the denominator; both reproductions divide by m, as the name requires, and so does this project.
- **Squared-dot-product interference.** The mean of (w_i · w_j)² over pairs i ≠ j, Gorton and Lewis's Section 3.3.2 statistic. It scales with the fourth power of the weights.
- **Fixed-energy interference.** The same mean divided by the square of the mean squared column norm. It does not change when W is multiplied by a constant. It responds to the arrangement of the stored features and to which features are stored: dropping one can raise or lower it, by the condition under the constructed-cases table.
- **Stored count.** The number of columns with norm at least 0.5 (a convention), read from the toy's weights; the ground truth the measures are checked against.
- **Effective feature count.** Bereska et al.'s measure: train a ReLU sparse autoencoder with an ℓ1 penalty on the activations, take each dictionary feature's share of total mean absolute activation, and report the exponential of the entropy of those shares.
- **Normalized TopK error.** The mean squared reconstruction error of a TopK sparse autoencoder with k active latents, divided by the total variance of the vectors it reconstructs (the fraction of variance unexplained). Gorton and Lewis's real-network measure, normalized so that it does not depend on a global scale. Dividing by the variance puts centered inputs, such as standardized ones, and uncentered inputs on the same footing, since a decoder bias reconstructs the mean at no cost.
- **Input conditions.** Every autoencoder measure is computed on the activations in one of three conditions. *Raw.* *Global rescale:* every activation of a model multiplied by one number, chosen so that the model's mean activation norm on the measurement inputs equals the mean over its set's reference models (the ε = 0 models in sets (a) and (b), all six models in set (c), the standard arm at the same sparsity in the toy), separately for clean and adversarial inputs. It leaves every angle unchanged, leaves the reference models at the scale the measure was designed for, and removes only the differences in norm between models; it is the scale control. Rescaling every model to unit norm instead would change the effective penalty of every autoencoder, the reference models' included. *Per-channel standardization:* zero mean and unit variance per channel over the measurement inputs, Gorton and Lewis's choice, which changes angles (two orthogonal vectors (1, 1) and (1, −1), with channel standard deviations 2 and 0.5, have cosine −0.88 after standardization).
- **Response to adversarial training.** On a model set, the least-squares slope, across training ε, of the measure divided by its mean over the ε = 0 models: Bereska et al.'s normalization.
- **Resource conventions.** What two compared codes are given equal amounts of: amplitude per concept, or total energy ‖W‖²_F.
- **Omission comparator.** A code of the same width that stores one concept per dimension and drops the rest.

## 3. The decision rule

Copied from the proposal (Methods, "The decision rule, per measure").

**Activation measures** (Bereska et al.’s count; Gorton and Lewis’s TopK error). For a measure on a model set at one stage, let P be its authors’ input condition (raw for the count, per-channel standardized for the TopK error) and G the global rescale. R_P and R_G are its responses to adversarial training in the two conditions, each with a 95 percent t interval from the least-squares fit across model runs (degrees of freedom: runs minus two). Δ is the slope of the per-model difference between the two normalized values, with its t interval, so the comparison is paired by model. An interval with an endpoint exactly at zero includes zero.

- **Not reproduced.** R_P’s interval includes zero or lies on the side opposite the published sign. Reported; it counts toward no explanation.

- **Changes under the control.** R_P reproduces the published sign; R_G’s interval includes zero or lies on the opposite side; and Δ’s interval excludes zero. For the count this outcome is a scale artifact. For the TopK error it means the published sign depends on per-channel standardization, since a global scale cannot change that measure.

- **Remains.** R_P reproduces the published sign and R_G’s interval excludes zero on the same side. The share Δ / R_P is reported beside it.

- **Inconclusive.** R_P reproduces the published sign, R_G’s interval includes zero, and Δ’s interval includes zero: the control did not measurably change the response, and the controlled response cannot be told from zero.

The published signs: the count rises with ε at the deepest stage of set (b) (Bereska et al.); the TopK error falls with ε (Gorton and Lewis, on set (a); on sets (b) and (c) the same sign is tested on models they did not measure). Beside every outcome the paper reports the ratio of clean-input mean activation norms between the largest-ε and the ε = 0 models (for the count, the adversarial-input ratio beside it): a result under the control is evidence about scale only where that ratio differs from 1. Set (c) has no ε, so there the slopes are replaced by the difference between the robust-data and non-robust-data models’ means of the normalized values (each normalized by the non-robust group’s mean), with Welch t intervals across the three seeds per group, and Δ is the per-model difference between the normalized P and G values, compared between the groups. The TopK error’s published sign maps to lower for the robust-data models; the count has no published sign on set (c), so its differences are reported without an outcome.

**Weight measures in the toy** (FPD and squared-dot interference). They cannot be rescaled as activations are, so their control is the weight-penalty arm, which has the adversarial arm’s FPD by construction. Each weight measure is judged on its own. Differences between arms are computed on restart values averaged over the superposition range, less any sparsities the tuning excludes, with Welch t intervals across the ten restarts.

- **Not reproduced.** The measure’s own adversarial-minus-standard difference has an interval that includes zero or lies above it.

- **Scale artifact.** Reproduced; the adversarial-minus-penalty difference in vulnerability has an interval that does not exclude zero on the side of lower vulnerability (it includes zero or lies on the side of higher vulnerability); and the penalty-minus-standard difference in vulnerability has an interval that excludes zero on the side of lower vulnerability, so matching the norm alone gives at least the gain adversarial training gives.

- **Remains.** Reproduced, and the adversarial-minus-penalty difference in vulnerability excludes zero on the side of lower vulnerability: adversarial training lowers vulnerability beyond what matching the norm does.

- **Inconclusive.** Otherwise.

The adversarial-minus-penalty difference in fixed-energy interference is reported beside every outcome, with the same difference in stored count. Where the arms’ stored counts agree, the fixed-energy difference says whether adversarial training changes the arrangement of features beyond what the norm change does; where they differ, a dropped feature can move it in either direction, and the paper reports the two together.

**The count in the toy** has no published sign there, so it is read against the stored count: its adversarial-minus-standard difference in each input condition, beside the same difference in stored count and in fixed-energy interference, and Δ between the raw and globally rescaled conditions. Each is averaged over the same superposition range, less any excluded sparsities, as for the weight measures; each arm’s count at every sparsity in that range is plotted, and no outcome is computed per sparsity. P3 found the count near 40 over most of that range, so the paper reports the average with that plot.

## 4. Preconditions and checks

Copied from the proposal (Methods, "Preconditions and checks").

- **P1, week 1.** Bereska et al.'s pipeline completes its testing mode (one epoch, ε in {0, 0.01}) on a free GPU, with wall time per epoch recorded for standard and for PGD training. The compute request uses this timing.
- **P2, weeks 1 and 3.** Week 1: the released architecture that matches Gorton and Lewis's stated stage widths (ResNet-50, found on October 17; their text names ResNet-18). Week 3: on that architecture, the per-channel standardized TopK error falls from ε = 0 to ε = 5 at the deepest stage, as in their Figure 5. If it does not, the check is repeated on the released ResNet-18 models, about one more T4-hour, and set (a) uses whichever architecture reproduces the figure. If neither does, set (a) is reported as not reproducing their result, and its other readouts are reported without that claim. An answer from the authors about which models they measured decides the architecture in place of this check.
- **P3, week 2.** The effective count tracks the stored count on the toy's standard arm, raw condition, with a Spearman correlation of at least 0.9 across sparsities and restarts (a convention near Bereska et al.'s 0.94). If it does not, the count is reported as not validated at this size, and its real-network results are read as reproduction only.
- **P4, week 2.** The standard arm's FPD follows Gorton and Lewis's Figure 2: near 1 at S = 0 and rising with S, within 10 percent (a convention) of the fpernice reproduction's saved values at each sparsity.
- **P5, week 3: the count's response to activation scale.** The explanation for the count rests on one property: an ℓ1 autoencoder trained on activations multiplied by c at penalty λ has the same minimizers as one trained on the original activations at λ / c. Training does not always find minimizers, and Bereska et al.'s stability check shows only that the count ranks toy models sharing one scale correctly, so the response is measured. On one ε = 0 model of set (b), at the deepest stage, on clean inputs: the effective count at λ = 0.1 on activations multiplied by c in {0.5, 1, 2, 4}, and on unscaled activations at λ in {0.2, 0.1, 0.05, 0.025}, the matching penalties; the normalized TopK error at the same c; five autoencoder seeds each. The grid of c is a convention spanning a factor of eight. Registered predictions: the count rises with c; the count at scale c equals the count at penalty λ / c within 5 percent (a convention); the normalized TopK error does not change with c; and, if X5 is committed first, the count at each scale matches X5's predicted curve. If the count's change from c = 0.5 to c = 4 has an interval that includes zero (Welch t across the five seeds at each end), the count does not respond to scale over a factor of eight, the scale explanation for the count is dropped in week 3, and the paper is written as the comparison of what each measure tracks. It needs one standard model and hours of compute on a free tier.
- **Calibration, week 4.** The ratio of mean activation norms between set (b)'s ε = 0.03 and ε = 0 models, read on P5's curve (interpolated in log c), predicts the change in the clean-input count from ε = 0 to 0.03 that scale alone produces. If the ratio lies outside P5's grid, P5 is rerun at that ratio. If the predicted change is less than half the observed change (a convention), scale accounts at most for the sign of the published result, and the paper says so.
- **Manipulation check, week 4.** In set (b), PGD accuracy at ε = 0.03 of the ε = 0.03 models exceeds that of the ε = 0 models by at least 20 points (a convention). If it does not, adversarial training did not take, and the set is retrained before any measure is read.
- **Dry runs.** Every pipeline check uses restart 0 in the toy and, in set (b), week 1's testing-mode run. These runs are outside the grid, and their values enter no result.

Values measured in week 2:

- **P4 (B, Mahesh): pass.** All ten compared sparsities are within 10 percent of the fpernice reproduction's saved FPD, with gaps of both signs; the largest is −5.1 percent at S = 0.7142. The team's value is the standard arm's mean FPD over restarts 1 to 10, interpolated linearly in log(1 − S) to fpernice's sparsities; the gap is team / fpernice − 1. fpernice's five sparsities above S = 0.9 (0.9183 to 0.9700) lie beyond the grid's end and are not compared. Nothing was tuned toward fpernice's values. Reference: `data/metrics.npz` of fpernice-google/superposition-adversarial-toy at commit `89d6c1d`, sha256 `4c828664d7cbbb1c5c9cdfe6ad5e5fe28f7a6d5d0a1bddc4da77c314eb743ff5`. Evidence: `scripts/toy/week2_b2/p4.json` (commit `87df79a`, computed by the code at `af8c054`), read from `scripts/toy/week2_b1/standard_grid.json` (commit `ddcd9c6`), both on branch `toy-week2-b1`.

| S | fpernice FPD | Team mean FPD | Gap |
| --: | --: | --: | --: |
| 0.0000 | 1.004 | 1.011 | +0.7% |
| 0.2216 | 1.080 | 1.088 | +0.7% |
| 0.3940 | 1.367 | 1.397 | +2.2% |
| 0.5283 | 1.882 | 1.924 | +2.2% |
| 0.6328 | 1.972 | 2.023 | +2.6% |
| 0.7142 | 2.160 | 2.050 | −5.1% |
| 0.7775 | 2.597 | 2.621 | +0.9% |
| 0.8268 | 3.244 | 3.180 | −2.0% |
| 0.8652 | 3.906 | 3.913 | +0.2% |
| 0.8950 | 4.727 | 4.719 | −0.2% |

- **P3 (B, Mahesh): fail.** The Spearman correlation of the raw count with the stored count, across all 300 standard-arm models (30 sparsities, restarts 1 to 10), is 0.551, against 0.9. By the rule above, the count is reported as not validated at this size, and its real-network results are read as reproduction only. The count is count.py's (task C3): 200 atoms, fitted to each model's 10,000 hidden codes at autoencoder seeds 1001 and 1002, the model's count the mean over the two. count.py's loss and count were checked against Bereska et al.'s code (commit `acd8e776`, `experiments/adversarial/sae.py:163` and `evaluation.py:85,122-143`) and match. What decided the correlation: up to S = 0.2721 the raw count rises with the stored count (11.4 to 23.7 against 16.5 to 28.6); from S = 0.3277 on, 480 of 500 raw fits have exactly 40 of the 200 atoms firing, twice the hidden width, and the mean raw count stays between 34.8 and 40.0 while the stored count rises from 31.8 to 95.6. Recorded beside it: the global rescale's correlation is 0.556 and the per-channel standardized count's −0.526 (39.7 to 40.0 at every sparsity). Nothing was tuned toward a pass. Evidence: `scripts/toy/week2_b3/p3.json` and its README (commit `1ef72a1`, computed by the code at `4c4cbaa`), branch `toy-week2-b1`.

- **P2 (C, Ashlesha):** ResNet-50 matches the stated stage widths (256, 512, 1024, 2048). Evidence: PR #7, branch `ashlesha/d1-architecture-from-stage-widths`, commit `6c7bb13`; this is width matching, not the week-3 reproduction.

## 5. Primary, secondaries, predictions, falsification

Copied from the proposal (Methods, "Primary, secondaries, falsification").

**Primary, registered before any measure is computed on a set (b) model trained with ε > 0.** Each activation measure's outcome by the rule above on set (b) at the deepest stage: the count (raw against global rescale) and the TopK error (standardized against global rescale). Two tests, one per measure; no correction is applied across the two, and the paper says so. It is computed at three runs per ε in week 4 and at five runs per ε in week 9 (extension X2); both are reported, and the five-run result is the registered one if X2 completes.

**Secondary, ranked.** (1) The toy outcomes for FPD and squared-dot interference, and the fixed-energy interference difference between the adversarial and penalty arms. (2) The count against the stored count in the toy. (3) Set (a) at the deepest stage. (4) Set (c): both measures, robust against non-robust training data, in all conditions. (5) The other stages of every set. (6) The constructed cases against their table. (7) The robustness readouts beside each measure, and the matched-detector error and worst-case cosine in the toy. (8) The comparison statistic’s agreement with the count on set (b): the Spearman rank correlation across the models, within each input condition, each model’s autoencoder fits averaged first, with scatter plots; it tests whether the two order the models the same way, not whether their values are equal.

**Predictions, registered.** FPD and squared-dot interference: scale artifact. The count on set (b): changes under the control (a scale artifact). The TopK error on sets (a) and (b): remains, so that on real networks the disagreement comes from the count alone. No directional prediction for set (c) or for the fixed-energy interference difference.

**Falsification.** The scale explanation fails for the count if P5 finds that the count does not change with activation scale, or if, on set (b), its published sign is reproduced and remains under the global rescale. It fails for FPD if the adversarial arm's vulnerability is lower than the penalty arm's. The paper's explanation of the published disagreement fails if no measure's outcome is "changes under the control" or "scale artifact", in the toy or on the primary; the paper is then the comparison of what each measure tracks.

**The constructed cases' predictions**, copied from the proposal (Methods, "Exact analysis"). The FPD and interference entries follow from the definitions, the drop row's under the condition below the table; the autoencoder columns are predictions.

| Change to a fixed code | FPD | Squared-dot interference | Fixed-energy interference | Effective count (autoencoder retrained at fixed penalty) | Normalized TopK error |
|---|---|---|---|---|---|
| Multiply weights by t < 1 | × t² | × t⁴ | unchanged | falls, since the fixed penalty acts as λ/t | unchanged |
| Rotate to reduce overlap at fixed norms | unchanged | falls | falls | changes; direction measured | falls |
| Drop a feature | falls | does not rise | depends on the dropped feature (below) | falls | falls |

In the drop row the code keeps all n concepts, and the dropped one is missed whenever present. Squared-dot interference falls unless the dropped feature overlaps no other. Fixed-energy interference falls exactly when 2A/Q > 2q/E − (q/E)², where q is the dropped feature's squared norm, E the total squared norm, A the dropped feature's summed squared overlap with the others, and Q the ordered off-diagonal sum; a feature that is weak but overlaps little raises it (week 2's A1 has a case where it rises by 39 percent).

- **Additional constructed-case predictions (A, Indranil):** none. The prescribed calculation is already complete (PR #9, `e7cf576`), and no observed result is relabelled as a prospective prediction. The corrected table above governs.

## 6. Sizing and resolution

Copied from the proposal (Methods, "Sizing and resolution").

Three runs per ε is Bereska et al.’s number; with twelve models, the slopes’ t intervals have ten degrees of freedom. The three ε = 0 models of set (b) (seeds 42, 43, and 44) train first, on a free tier, at a few T4-hours each. In week 2, σ, the standard deviation across them of the count normalized by its mean under the global rescale, gives the projected half-width of R_G’s interval. Three models estimate σ poorly, so the projection uses σ’s upper 80 percent bound, 2.12σ (a convention): about 122σ at three runs per ε and 89σ at five. If the three-run projection exceeds a quarter of the published response (a convention; Bereska et al.’s Figure 8b, read at layer 4 in its 1× panel, gives a normalized slope of 59.16 per unit ε, read in week 2, so 14.79), the primary is registered at five runs per ε from the start and X2’s runs move into weeks 3 to 5; if the five-run projection also exceeds it, the mentor decides before the freeze. The preregistration records the values. Ten toy restarts and two autoencoder seeds are conventions.

Values measured in week 2 (week 2, C4):

- **Baseline count dispersion (C data, independently recomputed by A):** global-rescale sigma = 0.0152437526604; raw sigma = 0.00983482796875, using sample SD (ddof=1) divided by the mean across three model-level counts. Evidence: `7b8ff07`, `scripts/set_b/week2_c3/{raw,rescale}_run_{0,1,2}.json`; C4 owner calculation is supplied and independently checked below.
- **Published response (C, Ashlesha):** Figure 8b, 1x, layer 4; owner readings from PR #16, `4352efe`, `scripts/set_b/week2_c4/fig8b_1x_layer4_read_values.csv`. These are figure readings, not new experiments.

  | epsilon | clean | adversarial | mean |
  |---:|---:|---:|---:|
  | 0.00 | 1.0000 | 1.0000 | 1.00000 |
  | 0.01 | 2.1308 | 2.1431 | 2.13695 |
  | 0.02 | 2.6684 | 2.6504 | 2.65940 |
  | 0.03 | 2.7971 | 2.7986 | 2.79785 |

  Least-squares slope = 59.16 per unit epsilon; quarter-response threshold = 14.79. Independently recomputed from the supplied readings.
- **Resolution projections (C, Ashlesha):** using the registered upper-sigma factor 2.12, half-widths are 1.859076715 (three runs per epsilon), 1.357950072 (five), and 2.441632696 (six-model endpoint fallback). Evidence: PR #16, `4352efe`, `scripts/set_b/week2_c4/c4_resolution.json`; independent arithmetic in the A2/A3 audit. These are projections from three baseline models, not guaranteed realized precision.
- **Sizing decision (C, Ashlesha):** three runs per epsilon, five through X2. Three-run projected half-width 1.85908 is below the threshold 14.79; owner decision supplied in PR #16 and confirmed 28 October.

## 7. The measures, as implemented

**The effective count.** `src/iuha/measures/count.py`, with the contract in week 2's task C3: the model in evaluation mode; Bereska et al.'s autoencoder (tied, ReLU, ℓ1 at λ = 0.1, expansion 4, 200 atoms in the toy, Adam at 10⁻³, batch 128, up to 800 epochs, patience 50, best state kept by deep copy); 10,000 rows drawn by the autoencoder's seed from the 10,000 measurement images; the count over all images, summed over positions; clean inputs at seeds s1 and s2 and adversarial inputs at s1 and s2 (s3 and s4 at ε = 0), the model's count the mean of the clean mean and the adversarial mean. The mean activation norm is the mean, over all image × position rows of the 10,000 measurement images, of each row's ℓ2 norm, clean and adversarial separately.

**Comparison statistic.** Copied from the final proposal's Methods list of measures (added after P3).

a comparison statistic for the count, which needs no autoencoder, added after the count’s toy validation (P3) failed and stated as such in the paper: with M = (1/N) Σ x xᵀ the uncentered second-moment matrix of the activations, over the same image × position rows the count’s activity is summed over, and u_1, …, u_d its eigenvectors, the totals a_k,+ = Σ max(u_kᵀx, 0) and a_k,− = Σ max(−u_kᵀx, 0) over those rows, their shares s among the 2d totals, and exp(−Σ s log s), in each input condition. M = Σ + μμᵀ includes the activations’ mean μ; the mean direction is one of M’s eigenvectors only when it is one of the covariance Σ’s;

**The normalized TopK error.** `src/iuha/measures/topk.py`: x̂ = W_dec · TopK_k(W_enc(x − b_pre) + b_enc) + b_pre, with b_pre initialized to the per-channel mean of the training rows; error = Σ‖x − x̂‖² / Σ‖x − x̄‖², x̄ the per-channel mean over the same rows; clean inputs, all positions of the 10,000 images; expansion 8, batch 4096, Adam at 5 × 10⁻⁴, until the loss changes by less than 1 percent between epochs, at most 50 epochs.

**The decision rule's code.** `src/iuha/decision.py`, as specified in week 2's task B5.

- **Module status (owners B/C):** `count.py` merged in PR #12, commit `7b8ff079f1cd59553df149fec6dd7ca4cd20fb19` (`src/iuha/measures/count.py`). `decision.py` and `topk.py`: not merged; the specification above governs. Status checked 30 October against pinned main. Monica's approved PR #13 fallback governs unmerged modules; add their actual merge references in dated sections after freeze if still unmerged at that time.

## 8. Set (b)'s settings

Copied from the proposal (Methods, "Real network: three model sets").

**Where Bereska et al.’s paper and released code differ.** Training batch size (128 in the paper’s Appendix B.5.2, 256 in the code), the count autoencoder’s samples (10,000 test images in Appendix B.6, training images in the code), and early-stopping patience (50 and 10). The code also sets four defaults the paper does not state, which this project keeps: a training loss half clean and half adversarial, ε raised from 0.33ε to 0.66ε to ε at 20 and 50 percent of the epochs, run seeds of 42 plus the run index, and the model after the last of the 200 epochs, since their CIFAR-10 configuration turns early stopping off (use_early_stopping: False) and the best-epoch copy their training loop keeps is shallow, so it holds the final weights in any case. The code’s default configuration also trains on classes 0 and 1 only; this project uses all ten, and the message to the authors asks which their figure used. The paper’s stated values govern, since the published figures are what is reproduced, and the code’s defaults govern everything the paper does not state. One exception: the paper’s Equation 5 sums the reconstruction error and the ℓ1 penalty over each input, while the code averages each term, so a penalty λ in the code’s form equals λ·d/K in the paper’s, with d the activation dimension and K the number of autoencoder units. This project uses the code’s form at λ = 0.1, as the released adversarial-training code does: the paper’s form at 0.025 at set (b)’s deepest stage, and at 0.01 in the toy. The set (b) owner writes to the authors in week 1 to confirm the settings behind their Figure 8b and the architecture of their width sweep (X4). An answer received before set (b)’s adversarial runs start replaces these choices, and the preregistration records the final values.

- **Actual set-(b) baseline settings (C, Ashlesha):** batch 128; all ten classes; 200 epochs; training seeds 42,43,44. Count fits use test-image activations, lambda 0.1, expansion 4, batch 128, patience 50 and best-state deep copy, as recorded in C3 JSON. Authors had not replied as last reported 26 October. C2/C3 use epoch-200 `model.pt`, matching the corrected recipe above; no checkpoint recomputation is required (Monica’s PR #13 review and main `13b7860`). Evidence: PRs #10–12 and their pinned README/notebook/JSON artifacts.

## 9. Other values set in week 2

- **The sparsity grid and the attack radius (B, Mahesh).** The grid is stated in Gorton and Lewis's Section 3.2, not 3.1: "we vary the feature density (1 − sparsity) exponentially from 1.0 to 0.1, training 30 models simultaneously with different sparsity levels"; Section 3.1.4 trains the adversarial arm "over the same range of feature densities". Implemented as S = 1 − 10^(−k/29), k = 0 to 29: 0.0000, 0.0763, 0.1468, 0.2120, 0.2721, 0.3277, 0.3790, 0.4264, 0.4702, 0.5106, 0.5480, 0.5825, 0.6143, 0.6438, 0.6710, 0.6961, 0.7193, 0.7407, 0.7605, 0.7788, 0.7957, 0.8113, 0.8257, 0.8390, 0.8513, 0.8626, 0.8731, 0.8828, 0.8917, 0.9000. The attack radius: Section 3 gives two, one per use. The attack that measures vulnerability, Section 3.1.3: "We set ϵ to 10% of the average input norm", one radius for every input in a batch. The attack inside adversarial training, Section 3.1.4: "We use L2 attack with ϵ = 0.1∥x∥2", each input's own norm. Both are the attack of Section 3.1.3: "We add a small amount of noise to avoid gradient issues, and then do a one-step gradient L2 attack"; the noise's standard deviation, 10⁻⁴, is Brokttv's value, since the paper gives none. Evidence: `config.toml`, section `[toy]` (`density_max`, `density_min`, `grid_points`, `attack_radius`, `attack_norm_measure`, `attack_norm_train`, `attack_noise`), and `ToySettings.sparsity_grid` in `src/iuha/toy/settings.py`, branch `toy-week2-b1` at `87df79a`.
- **The superposition range (B, Mahesh).** Grid indices 4 to 29, S = 0.2721 to 0.9000: 26 of the 30 sparsities, contiguous. At each, the standard arm's mean FPD over restarts 1 to 10 exceeds 1.1. The boundary is clear of noise: the mean FPD is 1.081 (restart standard deviation 0.002) at S = 0.2120, the last sparsity below, and 1.126 (0.003) at S = 0.2721, the first inside, each more than six standard deviations from 1.1. The range is neither empty nor every sparsity, so it needed no decision by the mentor. Evidence: `scripts/toy/week2_b2/p4.json`, field `superposition_range` (commit `87df79a`, branch `toy-week2-b1`).
- **The weight-penalty arm's tuning and inclusion rule (B, Mahesh).** The penalty arm adds a coefficient times ‖W‖²_F to the standard loss (the bias is not penalized) and is seeded as the other arms, so the three arms at one seed start from the same weights and inputs. *Tuning:* at each sparsity, bisection on the log of the coefficient over [10⁻⁵, 10⁻¹], at most 20 steps, until the mean FPD over tuning seeds 101 to 103 is within 2 percent (relative) of the adversarial arm's ten-restart mean FPD; a mean above the target raises the coefficient. If no step is within 2 percent, the closest step is reported, marked not converged, and posted. *Inclusion:* a sparsity is kept if the penalty arm's ten-restart mean FPD is within 5 percent (relative) of the adversarial arm's; it is checked and posted before any other readout is computed on a penalty-arm grid model, and the excluded sparsities are dropped from every arm. *The S = 0.9 test:* against the restart-0 adversarial model retrained on the corrected code (FPD 3.764247, identical to the dry run's), the tuning converged in three steps (coefficients 10⁻³, 10⁻⁴, 3.162 × 10⁻⁵) at 3.162 × 10⁻⁵, with mean FPD 3.8185, +1.44 percent. Only FPD was recorded on the tuning models. The inclusion rule waits for week 3's ten-restart means and is tested on constructed values. Evidence: `config.toml`, section `[toy_penalty]`, and `src/iuha/toy/penalty.py` (commit `f02a682`); `scripts/toy/week2_b4/tuning_s09.json` and its README (commit `72cd9d3`), branch `toy-week2-b1`.
- **Set-(a) preprocessing and subset (C, Ashlesha):** the preprocessing of Salman et al.’s released evaluation code; its settings/version are recorded with C5’s image-ID commit before set-(a) measurement. The subset is 10,000 ImageNet validation images drawn with seed 2001 (`config.toml` `[seeds].imagenet_subset` at `076c7b2`); `[real_network].imagenet_subset = 10000` is the size, not the seed. The image-ID list is supplied in PR #18 at `b965a46`, `scripts/set_a/week3_c5/imagenet_val_subset.csv`, SHA256 `2b5064264686992617c6bfa4fd815e1aee0a5edcb2637195aa980c9195e75b76`; 10,000 unique sorted IDs, ten in each of 1,000 classes, checked here. Dataset revision `49e2ee26f3810fb5a7536bbf732a7b07389a47b5`. The exact preprocessing settings/version remain governed by Monica’s Salman-code fallback, rather than being inferred from a subset-generation script.
- **Constructed bases (A, Indranil):** pentagon total energy 2; independent uniform angular perturbations in [-10,+10] degrees, seed 2026102601, presence 0.2. Corrected standard toy S=0.9, restart 1, checkpoint SHA256 `65293342321babcf6baff0c31bf4c7eaf4083f56b80667ac2fd9a17b3ec6599e`. Both conventions confirmed in Monica’s PR #9 review; complete tables/code at `e7cf576`.

## 10. Seeds

| What | Seeds | Owner |
|---|---|---|
| Toy restarts (grid) | 1 to 10; restart 0 is a dry run outside the grid | B |
| Toy tuning | 101 to 103 | B |
| Set (b) runs | 42, 43, 44 (45, 46 in X2) | C |
| Set (c) runs | 42, 43, 44 for each of robust_CIFAR and non_robust_CIFAR, using set-(b)'s 42 plus run-index rule; confirmed by Monica's Slack reply supplied 30 October; configuration `[exact.week2_a2_a3.set_c]` | B |
| Autoencoder seeds s1 to s4 | 1001, 1002, 1003, 1004; `config.toml` `[seeds].autoencoder` at C0 commit `076c7b2` (PR #15 merge) | C |
| Order of the 10,000 CIFAR-10 test images used for every activation extraction on sets (b) and (c) (week 2, C2) | 42; `config.toml` `[seeds].image_order` at C0 commit `076c7b2` (PR #15 merge); C3 fingerprint a903dedb0eb5cfd3 | C |
| ImageNet subset | 2001; `config.toml` `[seeds].imagenet_subset` at C0 commit `076c7b2` (PR #15 merge). Subset size is separately `[real_network].imagenet_subset = 10000`; the image-ID CSV is committed in PR #18 at `b965a46`. | C |
| Pentagon perturbation, column removal, and other constructions | 2026102601; weakest base-stored norm removed, first index within 1e-12 on ties; toy sample seed 2026102602; rotation deterministic. PR #9, config.toml | A |

## 11. Measurement decisions

Copied from the proposal (Appendix A).

| Decision | Value | Derivation |
|---|---|---|
| Toy model | Elhage's ReLU autoencoder, n = 100, m = 20, uniform importance, amplitudes uniform on [0, 1] | Gorton and Lewis Section 3.1, inherited |
| Toy training | Adam 10⁻³, 150,000 steps; sparsity grid from their Section 3.1 | Inherited; grid copied in week 1 |
| Toy attack | One-step gradient ℓ2 at 10 percent of each input's own norm in adversarial training, and of the mean input norm when measuring vulnerability; adversarial arm on an equal clean and attacked mixture | Gorton and Lewis, Sections 3.1.4 and 3.1.3 (open item 1, settled in week 2) |
| Weight-penalty arm | Plain ℓ2 penalty; coefficient by bisection on its log over [10⁻⁵, 10⁻¹], at most 20 steps, to the mean FPD of seeds 101 to 103 within 2 percent of the adversarial arm's; a sparsity kept if the ten-restart means are within 5 percent | The fpernice arm; bracket, steps, 2 and 5 percent conventions |
| Restarts | 10 per cell | Convention; minutes per batched run |
| Superposition range | Standard arm's mean FPD above 1.1 | Convention; fixed before other arms are read |
| Stored count | Columns with norm at least 0.5 | Convention |
| Toy autoencoder | ℓ1, 200 atoms, λ = 0.1 | Twice the true count, the ratio Bereska et al. validated |
| Count validation (P3) | Spearman at least 0.9 with stored count | Convention near their 0.94 |
| Toy detection error | Simulation, 10⁵ samples, codes at the standard arm's mean total energy, σ in {0.05, 0.1, 0.2, 0.4} × mean code norm | Uniform amplitudes rule out the binary formulas; equal-energy convention; grid a convention |
| Worst-case readout | M_i = G_ii / √(Σ_j G_ij²) | Section 14 of Indranil's write-up; scale-free |
| Set (a) | Salman et al. ImageNet models, ℓ2 ε in {0, 1, 3, 5}; architecture by P2; 10,000 validation images by seed | Gorton and Lewis's models; subset size a convention |
| Set (b) | Bereska et al.'s CIFAR-10 recipe: ResNet-18 without max-pooling, batch 128, 200 epochs, PGD-10 at 2/255, ℓ∞ ε in {0, 0.01, 0.02, 0.03}, 3 runs (seeds 42 to 44; 45 and 46 in X2), loss half clean and half adversarial, ε ramped as in the code | Inherited; the paper's values where paper and code differ, pending the authors' answer |
| Set (c) | Same code, standard training on `robust_CIFAR` and `non_robust_CIFAR`, 3 seeds | Ilyas et al.'s datasets; seeds a convention |
| Stage | Deepest residual stage first, then the others | Both papers report there |
| Count autoencoder | Tied, ReLU, ℓ1 λ = 0.1 on averaged terms (the code’s form; the paper’s summed form at 0.025 at set (b)’s deepest stage), expansion 4, Adam 10⁻³, batch 128, up to 800 epochs, patience 50, 10,000 test images, fit on 10,000 rows drawn by seed | Bereska et al.’s Appendix B.6; the row count from their code |
| Count inputs | Separate autoencoders on clean and on own-attack adversarial inputs; model's count is their mean | Their code fits both; the mean keeps the model as the unit |
| TopK autoencoder | x̂ = W_dec · TopK_k(W_enc(x − b_pre) + b_enc) + b_pre, b_pre initialized to the per-channel mean; k = 16 (8, 32 secondary), expansion 8, batch 4096, Adam 5 × 10⁻⁴, clean inputs, stop at under 1 percent loss change per epoch or 50 epochs; error Σ‖x − x̂‖² / Σ‖x − x̄‖², x̄ the per-channel mean | Gorton and Lewis Appendix B; k and stopping rule conventions; the variance denominator puts centered and uncentered inputs on one footing |
| Autoencoder seeds | 2 per measure per model, averaged | Convention; their spread is the autoencoder noise |
| Input conditions | Raw; global rescale to the mean activation norm of the set's reference models; per-channel standardization | Global rescale preserves angles, keeps the reference models at their own scale, and is the control |
| Published conditions | Raw for the count; standardized for the TopK error | Each measure's authors |
| Response | Least-squares slope across ε of the measure normalized by its ε = 0 mean | Bereska et al.'s normalization |
| Intervals | 95 percent t intervals across model runs; Δ paired by model; Welch t across restarts in the toy | Model run and restart are the units |
| Outcomes | Not reproduced; changes under the control (scale artifact for the count and weight measures; standardization-dependent for the TopK error); remains; inconclusive | Rule in Methods |
| Primary | Both activation measures on set (b), deepest stage; 3 runs in week 4, 5 runs registered (X2) | One set with model seeds; both papers report at that stage |
| Resolution | σ from the three ε = 0 runs under the global rescale; upper 80 percent bound 2.12σ; half-width about 122σ at three runs, 89σ at five; five runs from the start if the three-run value exceeds a quarter of the published response (14.79, from a slope of 59.16 read from Figure 8b in week 2) | Conventions for the bound and the quarter |
| Manipulation check | ε = 0.03 models at least 20 points above ε = 0 models in PGD accuracy at 0.03 | Convention |
| Robustness readouts | PGD-20 at each set's threat model and largest radius; Gaussian noise of norm σ in {0.05, 0.1, 0.2, 0.4} × mean input norm | Conventions |
| Cross-set comparisons | Reported; every claim is within one set | Sets differ in data, threat model, and recipe |
| P5 and calibration | c in {0.5, 1, 2, 4}; λ in {0.2, 0.1, 0.05, 0.025}; 5 seeds; 5 percent equivalence; fails if the change from c = 0.5 to 4 has an interval including zero; calibration: predicted change below half the observed means sign only | Conventions |
| X3 | Dictionary × 2; nearest equal-norm tight frame; 25 percent of columns removed | Conventions |
| X4 | Widths {0.25, 1, 2}, ε {0, 0.03}, 2 seeds; set (b) serves as width 1 only if their 1× is the standard ResNet-18 | Bereska et al.'s width comparison, reduced to the end points of ε; architecture from the authors or the week-4 match |

## Changes after the freeze

Dated sections only, newest last. Each states what changed, why, and whether any data had been seen.

### 2026-11-01: decision.py merged (B, Mahesh)

**What changed.** `src/iuha/decision.py` merged in PR #20, merge commit `8187f7e3438de20f5317132d93d14bdbf30fd881` (31 October, 03:47 UTC), after the freeze. Section 7 lists it as not merged at the freeze; this section records the merge. The specification above still governs, and the module implements it. Before merging, one line was changed so the code matches the frozen wording of the toy's scale-artifact condition (section 3, weight measures): an adversarial-minus-penalty interval that "includes zero or lies on the side of higher vulnerability" (commit `8cb670b`). The module had required the interval to include zero, so an adversarial arm clearly more vulnerable than the penalty arm returned "inconclusive"; it now returns "scale artifact", provided the penalty-minus-standard interval lies below zero. No rule changed.

**Why.** Section 7 asks for each module's merge reference in a dated section once it merges after the freeze.

**Data seen.** None that the rule decides on. No outcome had been computed with decision.py, and the toy's adversarial and penalty arms had not been trained. `topk.py` is in review (PR #22); its merge reference follows in its own section.

### 2026-11-02: constructed-case TopK setting and input/fit seeds (A, Indranil; proposed for review)

**What changes.** For the constructed cases only (Week 3 A1 / Week 4 A4), use TopK k = 1 for both the pentagon (hidden width 2, 16 latents) and the trained toy (hidden width 20, 160 latents). Expansion remains 8. This does not change the real-network primary k = 16 or its secondary k values. The five constructed-case autoencoder seeds are 1001, 1002, 1003, 1004 and 1005; the fifth seed was not specified at the freeze. Each code receives 10,000 generated input rows, using input seed 2026102803 with the base-code index as the second NumPy SeedSequence component. Reuse the same underlying concept samples across the four changes of each base code, as the exporter records.

**Why.** At the pentagon's width, k = 16 retains every latent, so the selection operation imposes no truncation. k = 1 is the smallest positive count and imposes truncation in both constructed cases. Scaling the real-network ratio 16/512 to widths 2 and 20, then rounding to a positive integer, also gives 1. The resulting activity fractions are not equal to the real-network fraction, and this convention does not guarantee any particular measured ordering. Seed 1005 completes the five-seed design without selecting a seed from outcomes; the input seed makes generation reproducible.

**Data seen and execution status.** The existing exact constructed-code results and preparation-only inputs were seen before this choice. No count or TopK SAE fit has run on these constructed inputs in this task. This addition and matching config await review and merge before fitting. The shared TopK implementation, including its auxiliary-loss and stopping-check decisions under PR #22, must also be reviewed and merged; this addition does not override those decisions. Historical k = 16 preparation was not a scientific fit and is superseded by the newly generated k = 1 job plan.

### 2026-11-02: X5 c=1 approximation check and P5 seeds (A, Indranil; for review)

**What and why.** Apply the October 26 fixed-orthogonal-decoder rule as an explicitly approximate diagonal-Gram prediction for the five P5 c=1 SAEs, epsilon=0 run0, clean layer4.1, lambda=0.1. Configuration and original proposed gates are in scripts/exact/week3_x5/ and config.toml [exact.week3_x5]. The five seeds are 1001–1005, matching the owner's c=1 manifest. The earlier constructed-case seed entry did not itself specify P5's five values.

**Data seen.** Only c=1 activations, encoder weights/biases and their saved counts were used. No other-scale or matching-penalty fit output was read. Rule 8470b09 and adapter b3234d8 were pushed before this numerical evaluation. HF input revision is 628480bdc872429e635bf6f36d18f58aa684dbcb; all six artifact hashes match the manifest. Owner confirmation remains needed for the timing of any target fits elsewhere.

**Applicability result.** The pre-existing proposed gate was <=5% relative c=1 count error for every seed. Errors are 5.8586%, 3.1911%, 4.8803%, 9.9483%, 4.8286% for seeds 1001–1005: the gate fails for 1001 and 1004. Independent replay matches the supplied SAE counts within 0.000001. This approximation is therefore not claimed as an applicable quantitative forecast. Its numerical means at c=0.5,1,2,4 are retained as 42.865875,51.466205,57.082674,60.312751, not observed target outcomes. No seed, tolerance or predictor was changed after seeing the failure.

**Unchanged tests.** P5's registered empirical scale response, scale-versus-penalty equivalence and TopK tests remain unchanged. This negative applicability result qualifies optional X5, not those tests. The proposed extra gates require mentor review and are distinct from P5's frozen 5% equivalence criterion. Review/merge of this dated record does not retroactively establish predictive success.

**Registered fourth P5 prediction.** The committed curve is tested as originally registered at c=0.5,2,4 using the 5% relative mean-count tolerance fixed in 8470b09; all three must pass. This is reported beside, not replaced by, the failed c=1 applicability check. The 5% tolerance is a convention (numerically the same as P5's separate equivalence tolerance). Ashlesha's PR #28 comment confirms that only c=1 fits had run before 6f949c5 and that all other scales and penalties ran afterward. That confirmation resolves the owner-timing condition recorded above. The predictor and gates are unchanged.

### November 3, 2026: one supplementary c=3 scale/penalty forecast (A, Indranil; proposed for review)

**What and why.** Prepare one supplementary numerical check of the actual tied-SAE scale/penalty relationship, separate from the frozen P5 grid and the original baseline-only X5 curve. Use the same standard set-(b) run-0 model, clean layer4.1 activations, 10,000 test images, 512 channels and 16 positions. The input tensor SHA256 is `fcdeb675e82d0aca4eff9877bbafcf2a22d6f58ce000390eee4b39baf023abff`. The shared `count.py` is unchanged, pinned by its LF-normalized SHA256 in `[exact.week4_sae_scale_validation]`; all AE settings and seeds 1001–1005 match P5. The exact objective identity maps input scale c at penalty lambda to unscaled input at lambda/c after multiplying the encoder bias by c. It does not guarantee Adam finds corresponding solutions.

**Order and prediction.** Only after this supplementary protocol is reviewed/merged and the owner confirms that both conditions have not been fitted or inspected: fit five unscaled references at the full-precision penalty `0.1 / 3.0`, retain every weight and fit record, independently replay their counts, and commit/push their mean as the numerical prediction. Only then fit five c=3, lambda=0.1 targets. Each target records the forecast commit; the code refuses target fitting without the committed numerical record and verified reference hashes. This prediction requires five extra reference fits and is not a count-from-c=1-lambda=0.1-only formula. A committed authorization records the actual mentor review and owner confirmation; its example is disabled.

**Decision and stopping.** Compare `abs(target_mean-reference_mean)/reference_mean <= 0.05`, using all five seeds at each side. This is the same mean-count convention as P5, not a confidence-interval equivalence test or a per-seed gate. Report every pair and the means. Counts are replayed with a separately specified numerical absolute tolerance of 0.0001 before prediction/reporting; that check is not the scientific 5% criterion. Stop after this one ten-fit comparison, pass or fail. No additional scale search, seed exclusion, optimizer retuning or TopK fit is authorized by this addition. Original P3 and X5 failures remain unchanged.

**Data seen.** The existing P5 c=0.5,1,2,4 and matching-penalty results have already been seen; their close mean agreement motivates this post-hoc supplementary choice, and is not itself new unseen evidence. The accessible HF snapshot recorded in `scripts/exact/week4_sae_scale_validation/hf_preparation_audit.json` contains no c=3 or matching-reference path. This does not establish absence of private/local runs; owner confirmation is still pending. No scientific fit for this supplementary task has run. Only synthetic protocol/gate fixtures and a metadata audit were used in preparation. If either proposed condition has already been inspected, do not label it an unseen test or select a substitute after viewing outcomes.

**Execution authority update, November 3, 2026 (before supplementary fits).** After the preparation above, the user explicitly instructed the agent to run the supplementary check and update the write-up. The exact branch implementation now permits `user-authorized-branch` execution from a committed source/protocol record; it does not assert mentor approval, owner attestation or a merge to team main. The ordinary reviewed-main route remains separate and unchanged. `user_execution_authorization.json` preserves the instruction and pending-review disclosure. A fresh `hf_execution_audit.json` records no matching paths in the accessible HF snapshot; private/local runs elsewhere remain unknown. Prediction-before-target timing is claimed only for this branch execution and its accessible inputs, not universal unseen status. All ten fresh fits use explicit TF32-off settings, the unchanged shared SAE recipe and the same five seeds, activation hash and 5% mean criterion. The numerical forecast must still be committed and pushed before targets. No fit had run at this protocol update. Results, including a failure, will be retained and reviewed afterward; original P3/P5/X5 gates are not rewritten.

**Review and interpretation update, November 3, 2026 (after the supplementary result).** Monica's approval on PR #30 confirms that the scale–penalty identity is P5's registered premise in section 4, with the encoder-bias transformation made explicit here. The existing c=0.5, 2 and 4 mean comparisons differ from their matched-penalty references by 0.63%, 1.70% and 2.16%, respectively: P5's registered second prediction passes its 5% mean-count criterion. These are registered P5 results, not new unseen evidence or a retrospective X5 success. Independent calculations and P5 fit paths/hashes are retained in `scripts/exact/week4_sae_scale_validation/p5_registered_comparison.json` and `p5_source_verification.json`, from HF revision `bea703835bed24f58996bc4f422167ce2dbeab49`. Cite Ashlesha's owner report once committed; it is not yet on main at this update. The main-text result is P5's scale response and scale–penalty agreement, with the objective identity as the reason.

The supplementary c=3 prediction was published before target fitting; its mean error is 2.2200%, passing the declared mean-count criterion. The five individual signed paired percentages have a descriptive 95% t interval [−5.7997%, +1.5376%], so c=3 alone does not establish agreement confined to ±5%. It belongs in the supplement, with this uncertainty beside the mean criterion. This is a post-result descriptive interval, not a changed decision rule. No forecast, training recipe, seed, tolerance, original outcome or frozen section is revised. The execution-time authority and data-seen statements above remain dated to their original events; the later approval and owner confirmation do not supply earlier approval.

### November 3, 2026: set (b) epsilon-zero NCSA controls (Week 4 A7, Indranil; for review before the primary)

**Question and models.** The registered epsilon-zero baseline was trained on T4 GPUs with the week-2 notebook; the nonzero-epsilon models train on NCSA with the launch kit. To measure sensitivity to that combined GPU/code-path difference, train three additional epsilon=0 ResNet-18 CIFAR-10 models, seeds 42, 43, 44 (run indices 0,1,2), using the same immutable kit commit as the nine adversarial runs, `485a9362e61b3ffc24b9f212a00f44df6d6eee6c`, and authors commit `acd8e776a7a484488726378724f4b1b047837947`. This comparison does not isolate GPU and code-path effects from one another.

**Training and storage.** The kit code is unchanged. `scripts/set_b/week4_a7/ncsa_epsilon0.toml` retains the pinned a100.toml values except the epsilon list (0 only) and a separate HF prefix `set_b_ncsa_controls/cifar10_resnet18/batch128`, so the original T4 files cannot trigger the kit's completed-run check. Preserve all ten classes, 200 epochs, batch 128, TF32 off, per_epoch_adv_eval=false, the 1,000-image monitor and ten-epoch checkpointing. Execution-only paths/caches go to NCSA scratch. A0 records all execution segments and available natural repeated-epoch comparisons. Start the three when slots free up without delaying the assigned nine; stop after their verified final models, retaining interruptions and all outcomes.

**Measurements and sensitivity report.** At layer4.1, C1 measures activation statistics; the count in its three input conditions on clean/own-epsilon adversarial activations with two SAE seeds; TopK error at k=8,16,32 on standardized/globally rescaled clean activations with two seeds; and the comparison statistic in the count's three conditions. Report NCSA and T4 baseline values side by side, seed by seed, using the same measurement protocol. C4 repeats the primary using these NCSA models as the epsilon-zero baseline and normalization/global-rescale reference, keeping the nonzero-epsilon models and decision rules fixed. Report it beside the registered primary, whose T4 baseline remains unchanged. The registered primary does not wait for A7. B2 independently rechecks both outcomes. No new pass/fail threshold is introduced for baseline sensitivity.

**Timing and data seen.** This addition is prepared following Monica's November 3 instruction, before any A7 control model is trained or inspected by this work and before this work computes the primary. Existing P5/toy findings and partial adversarial-training logs have already been seen; this is an explicitly dated additional sensitivity analysis, not an original frozen hypothesis. No A7 result, future review or primary outcome is claimed. The addition must be committed before C4 computes the primary; the original frozen text is preserved.

### November 5, 2026: topk.py merged, and the TopK stopping rule (B, Mahesh; proposed for review)

**What changed.** `src/iuha/measures/topk.py` merged after the freeze, in two pull requests: PR #22, merge commit `5b21ee10ce4a1ead30d9447990465d7783dbfb76` (November 5, 00:09 UTC), and PR #37, merge commit `5c875c484d0428b0b85f299eb96c305626f813e4` (November 5, 00:32 UTC). Section 7 lists it as not merged at the freeze; this section records the merge. The module's version is `topk.py 2026-11-03 v2`. Sections 7 and 11 still govern the reconstruction, the error Σ‖x − x̂‖² / Σ‖x − x̄‖², k, the expansion, the batch, the learning rate, b_pre's initialization and the 50-epoch cap. PR #37 adds the training details Monica's review of PR #22 asked for, from Gorton and Lewis's Appendix B where it states a setting and from Gao et al. (2024) where it is silent:

- AuxK, at Appendix B's top-k_aux of 512 and weight 1, capped at the dictionary size: the dead latents' 512 largest pre-activations, through a ReLU, reconstruct the residual of the main reconstruction.
- A latent is dead when it fired on no training row in the previous epoch, so AuxK starts at epoch 2.
- A unit-norm decoder: after every step, W_dec's columns return to unit norm, and each column's gradient component along it is removed.
- The training loss is the reconstruction error divided by the rows' variance (Gao et al.'s mse_scale), so AuxK's weight means the same at every activation scale. The reported error is section 7's formula, unchanged.

Three choices the registration does not state, from the review of PR #37: the encoder starts as the decoder's transpose, each epoch trains on its last partial batch (Gao et al.'s loader drops it), and the AuxK reconstruction leaves out b_pre, so b_pre gets no gradient from it.

**The stopping check.** Monica's review of PR #22 asked whether the registered rule (stop once the reconstruction loss changes by less than 1 percent between epochs) stops too early. `scripts/set_b/week3_b3_stopping/stopping_check.py` fitted one ε = 0 model of set (b) (run 0, layer4.1, P5's clean activations, 160,000 rows of 512 channels, sha256 `fcdeb675e82d0aca4eff9877bbafcf2a22d6f58ce000390eee4b39baf023abff`, as in P5's manifest), per-channel standardized, at k = 16 with both TopK seeds. Each fit ran all 50 epochs and scored every row after each. The result is `scripts/set_b/week3_b3_stopping/stopping_check.json`: commit `e0243b6`, a clean checkout, PyTorch 2.14.1 on Apple MPS, 254 to 257 seconds per fit, finished November 5 at 01:12 UTC.

| Seed | The rule stops at epoch | Error there | Error at epoch 50 | Gap |
| :-- | --: | --: | --: | --: |
| 1001 | 16 | 0.03348 | 0.02082 | 0.01267 |
| 1002 | 14 | 0.03544 | 0.02127 | 0.01417 |

The mean gap, 0.01342, is about 30 times the spread between the two seeds' errors at epoch 50 (0.00045). By the check's criterion, committed in its README before it ran, the 1 percent rule does not stand. The error, scored on every row after each epoch, falls at every one of the 50 epochs for both seeds. The training loss does not: the rule fires while the dead latents are being revived. They peak near 2,000 of 4,096 at epochs 6 and 7, number 214 and 325 at the rule's epochs, and are below 50 by epoch 21. The loss stalls there (seed 1002's rises at epochs 15 to 17), then falls by 2 to 6 percent per epoch over epochs 18 to 22. After the revival, the loss's change between epochs first drops below 1 percent again at epoch 27 (seed 1001) and 26 (seed 1002), and does so at five or six of the ten epochs from 41 to 50, while the error keeps falling. A 1 percent threshold on this loss stops on noise.

**Proposed rule.** Every scientific TopK fit runs all 50 epochs, the cap sections 7 and 11 already set. Each fit still records the epoch at which the 1 percent rule would have stopped, and the rule stops none. Every model, condition, k and seed then gets the same training. The error at epoch 50 has not converged: from epoch 49 to 50 it falls by 0.81 and 0.98 percent (0.00017 and 0.00021), under half the spread between the seeds. The reported error is therefore the error after 50 epochs, the same budget for every fit; this section does not propose more epochs. In the code this is `TopKConfig`'s default, `stop_early=False`, set in the same pull request as this section, with a test, so no fit can run on the old default in between. The rule covers the real-network fits: P5's TopK readings, set (a) and P2, and the primary and its secondaries. With every fit at 50 epochs, the check on one set (a) model that the README planned is not needed. The constructed cases (Indranil's section of November 2) have 10,000 rows, three batches per epoch at batch 4,096, and 16 or 160 latents; this check says nothing about whether they converge in 50 epochs, which is Indranil's call under that section.

**Data seen.** No scientific TopK fit had run before these two, with either version of topk.py. They saw one ε = 0 model at one stage, in the standardized condition only, at k = 16. No ε > 0 model and no globally rescaled input was fitted, so nothing the decision rule decides on had been computed. This model is one of the primary's three ε = 0 references, so its standardized error at k = 16 after 50 epochs (0.0208 and 0.0213) has been seen. The proposal rests on where the rule stops against the spread between the seeds, not on that value. AuxK, the decoder, the loss scaling and the check's criterion were committed (`9aac489`, `e0243b6`) before the check ran, and the result file records `e0243b6` and a clean checkout.

### November 6, 2026: A8 paper-form penalty check

The published Figure 8b ratio at epsilon 0.03 is about 2.80. The clean layer4.1 count ratio for C6's run-0 pair at the code's lambda 0.1 is 5.52. Check whether the paper's summed penalty convention accounts for part of this gap. With mean reconstruction loss across 512 channels and mean activity penalty across 2,048 units, lambda 0.4 in the code corresponds to lambda 0.1 in the paper's summed convention.

Use the C1 extraction pipeline on the pinned run-0 epsilon 0 and 0.03 final models, clean test inputs in the C1 order, layer4.1, full FP32. The C1 source revision and both tensor hashes are recorded. Fit the unchanged count.py at lambda 0.4 with C1's first two autoencoder seeds, 1001 and 1002, on each model. Report all four counts and the ratio of the model means beside 5.52 and 2.80. Stop after these four fits. If the ratio moves toward 2.80, Monica judges whether to add a lambda 0.4 sensitivity analysis beside the registered primary. This check defines no threshold and changes no registered primary rule.

Data seen before this addition: C1 and C6's lambda 0.1 results, P5 and its calibration, and the reported Figure 8b value. No lambda 0.4 fit on this pair has been run or inspected by this work. The dated protocol is committed before fitting.

### 2026-11-06: exploratory mean-removed count (A, Indranil; proposed for review)

Week 5 A5 asks whether the count's rise with training ε survives removing each input type's mean activation vector. Use the twelve models in the registered C1 T4-reference table at layer4.1. Reuse C1's test image order, the model's own adversarial inputs, and the same count settings, row sampler and two seeds per input type. For ε = 0, follow C1's convention of using the clean tensor again with the other two seeds for the adversarial slot.

For each model and input type, subtract the channel mean over all image-position rows and apply no further transform. Record the raw mean-energy share, defined as the squared norm of the mean vector divided by the mean squared row norm. Report the clean and adversarial counts and their equal-weight model average, alongside C1's raw counts. Average the clean and adversarial mean-energy shares to give each model one share. Using decision.py's least-squares slope and 95 percent t interval, report the centered and raw count slopes after normalizing each condition by its own ε = 0 mean, the paired slope of centered minus raw normalized values, and the slope of the unnormalized model mean-energy share. Use one GPU platform for the centered fits with TF32 off and record the platform, source hashes and C1 input checks. If activations must be regenerated, record the platform difference from C1 and any discrepancies in the activation statistics.

This is exploratory and has no pass threshold. The initial twelve-model budget is 48 fits, four per model. Apply the same settings to X2's eight additional models once their C1 readouts are available, and repeat the same summaries for the full twenty-model grid with 80 total fits. Preserve the twelve-model result separately. No extra seeds or conditions are planned. The registered C1 counts were available before this section. No mean-removed fit or mean-energy share has been computed for this task.

### 2026-11-07: A8 three-run penalty sensitivity (A, Indranil)

The run-0 clean ratio moved from 5.52 to 4.07 when the code penalty changed from 0.1 to 0.4, toward Figure 8b's 2.80. The mentor requested a three-run sensitivity check on November 6. At layer4.1, code λ = 0.4 corresponds to the paper's summed-form λ = 0.1. Test whether changing this penalty changes the size or classification of the count response under the C4 scale control.

Use the same twelve models and T4 baseline as the three-run C4 calculation, on the same clean and own-adversarial samples as C1. Fit the count at λ = 0.4, raw and globally rescaled to C1's fixed clean and adversarial reference norms. Keep the layer, model paths, attack, row draws, dictionary, optimizer and two seeds per input type fixed. At ε = 0 follow C1's clean-tensor reuse and four seed slots. Use one GPU platform with TF32 off. The runner regenerates activations and reruns PGD. A different GPU can change PGD random starts despite the same seed, so the sensitivity row can differ from C1 in adversarial samples as well as penalty. Within the sensitivity row, raw and rescaled fits use the same regenerated activations. Record the GPU and report regenerated clean and adversarial mean norms beside C1's.

Compute the C4 count row with the same decision function, published sign, clean norm inputs and ε = 0 normalization for each condition. Report per-model values, slopes with their 95 percent intervals, paired slope difference and outcome beside λ = 0.1. This is a sensitivity analysis. Stop after the 96 planned fits, with no new criterion or change to the registered result. The initial four clean fits and the existing C1/C4 values were known before this section. No full-grid λ = 0.4 fit has run.

### 2026-11-08: P5's TopK readings (prediction 3): Criterion and condition(C, Ashlesha; proposed for review)
Section 4 registers that "the normalized TopK error does not change with c" but gives no criterion for it. With the mentor's approval (Slack, November 6, 2026), this section fixes it before the first fit.

- **Criterion.** Prediction 3 holds if the normalized TopK error at each c in {0.5, 2, 4} lies within 5 percent of the error at c = 1, each the mean over P5's five seeds (`config.toml` `[seeds] p5_autoencoder`): the same mean criterion and convention as prediction 2. The Welch t interval for the error at c = 4 minus c = 0.5, across the five seeds at each end, is reported beside it as a description only, not as the criterion: an interval that includes zero would let a noisy result pass.
- **Condition.** Raw: the activations multiplied by c, with neither per-channel standardization nor the global rescale applied, since both would remove c.
- **Otherwise as registered.** The ε = 0 run 0 model of set (b), clean layer4.1 activations on the 10,000 test images (P5's, sha256 `fcdeb675e82d0aca4eff9877bbafcf2a22d6f58ce000390eee4b39baf023abff`), c in {0.5, 1, 2, 4}, k = 16, `topk.py` v2 with its defaults (every fit runs all 50 epochs, as the dated section of November 5 sets). Script: `scripts/set_b/week3_c4/p5_topk.py`.
No TopK fit on P5's activations has run when this section is committed.

### November 10, 2026: decision.py's set (c) comparison merged (B, Mahesh; proposed for review)

**What changed.** Set (c)'s comparison was added to `src/iuha/decision.py` in PR #63, merge commit `03b407713dc89ea64b8a973c8451e9ff895c840a` (November 11, 02:30 UTC), after the freeze. The section of November 1 records the module's first merge (`8187f7e`); this section records the second. `set_c_outcome` implements section 3's set (c) sentence. Each condition's values are normalized by the non-robust group's mean. R_P and R_G are the robust-minus-non-robust differences of the normalized values, and Δ is the same difference of the per-model P − G. Each has a Welch t interval across the three seeds per group. The TopK error's published sign maps to lower for the robust-data models and is classified by the unchanged four-outcome function. The count is reported without an outcome. The same pull request adds the count's adversarial-input norm ratio, which section 3 asks for, to set (b)'s result. Set (b)'s functions are otherwise unchanged. No rule changed. The rule leaves two choices open; Monica approved both (Slack and PR #63's review, November 10):

- **Set (c)'s norm ratio is the robust group's mean activation norm over the non-robust group's.** This holds on clean inputs and, for the count, on adversarial inputs. Section 3 defines the ratio as the largest-ε models' norm over the ε = 0 models', and set (c) has no ε. The non-robust group is the reference that normalizes set (c)'s values, so it is the denominator, the same orientation as set (b)'s.
- **The uncovered combination is raised with the values, as for set (b).** In that combination R_P reproduces the published sign, R_G's interval lies on the opposite side, and Δ's interval includes zero. None of the four outcomes covers it. On sets (a) and (b) it cannot arise, because Δ is the paired slope and its half-width is at most the sum of R_P's and R_G's. On set (c) it can, because each of the three Welch intervals has its own degrees of freedom, so Δ's interval can be the widest. decision.py then raises `UncoveredOutcome` instead of assigning an outcome, and the values are reported.

Two choices for measuring set (c) were also decided before any set (c) activation was extracted (Monica, Slack, November 10, and her review of PR #66, November 11):

- **The clean tensor fills the adversarial slot of the count and of the comparison statistic.** Set (c)'s models had no training attack, so their own radius is 0. As for set (b)'s ε = 0 models, the clean tensor fills the adversarial slot, with autoencoder seeds 1003 and 1004, and the count's adversarial-input norm ratio then equals the clean one. This is the literal reading of the registered count inputs, "own-attack adversarial inputs".
- **All six set (c) models are measured on Kaggle T4s with C1's pipeline,** recording the GPU and the PyTorch version. Set (c)'s claims are within set (c), so what matters is one platform for all six. Set (b), measured on an A100, is compared with set (c) only descriptively.

**Why.** Section 7 asks for each module's merge reference in a dated section once it merges after the freeze. Monica's review of PR #63 asked for this section before set (c) is measured.

**Data seen.** Set (c)'s six models had finished training (PR #62, merge commit `17aeec1`), so their training records were known: training losses, and accuracy on the real CIFAR-10 test set, clean and under attack at ε 0.01 to 0.03. No activation had been extracted from a set (c) model, so no activation norm, count or TopK error on set (c) had been computed. Nothing the rule decides on had been seen. Both choices were committed in `bbc90d3` (November 10, 17:28 UTC), and its tests use synthetic values only.

### November 16, 2026: ImageNet ResNet-18 series, timing and convergence decision (A, Indranil; PR #78)

This section records the order of events before classifying the already measured ImageNet ResNet-18 L2 series. It does not register a new prediction after seeing results or change the existing within-series decision rule.

- **Previously stated capacity prediction.** As "Beyond scale: additional factors" stated on November 7, our reading of Bereska et al.'s account predicts for the effective count that "the larger network moves it toward a rise at fixed task." This is the capacity prediction to report beside the ImageNet ResNet-18/ResNet-50 comparison. No directional prediction is added for the TopK error or the perturbation-model comparison.
- **Timing of the series comparison.** The ResNet-18 series was measured in week 5, before the rule for calling a sign difference between model series is fixed. That rule remains in week 6 A3, to be reviewed from Indranil's input and committed by Mahesh before the remaining series are measured. This section does not retroactively make that rule prospective for these existing ResNet-18 measurements.
- **Convergence and data already seen.** The epoch-41–50 diagnostic and the count/TopK values in PR #78 had been seen when Monica made the no-refit decision in her November 15 review and Slack reply. No 150-epoch refit is required: the refit compares epsilon=0 and epsilon=5, whose declines are almost equal (approximately 0.0086 versus 0.0083 standardized and 0.0087 versus 0.0087 rescaled). The diagnostic ratio crosses the set-(b) reference because epsilon=1 declines least and the SAE-seed spread is very small. By inference, longer fitting would change the endpoint ratio little; this is a mentor-approved interpretation of the diagnostic, not evidence from a new refit.

After this record is committed, apply the unchanged within-series decision rule and report its classification with the diagnostic and this no-refit reason beside it. There is one pretrained network per epsilon; the reading is preliminary and SAE seeds are not independent network-training replicates.

### December 5, 2026: the rule for calling a sign difference between model series, with the comparisons' and X6's predictions (week 6 A3; B, Mahesh, from Indranil's #81; proposed for review)

**What changes.** This section registers the comparison across model series (the proposal's package Z, as revised on November 30) and X6's predictions. The input is Indranil's, in PR #81: `scripts/exact/week6_a4/pretravel_review_input.md` at merge commit `9214f820005753f5d75a84bdee2cb63fcee39c01` (December 1), which Monica approved on November 19 and Ashlesha on November 20. No rule for sets (a), (b) or (c) changes.

- **The comparisons.** Each is between two series of MadryLab's released ImageNet models that differ in one property:
  1. **Capacity:** ResNet-18 ℓ2 against ResNet-50 ℓ2 (set (a)), both at ε 0, 1, 3 and 5.
  2. **Perturbation model:** ResNet-18 ℓ∞ at ε 0, 1, 4 and 8 (in units of 1/255) against the ResNet-18 ℓ2 series. Pairing the ℓ∞ radii with the ℓ2 radii by clean accuracy is the plan's convention, not an equal threat-set size.

  The task-complexity comparison (CIFAR-10 ResNet-50s against set (a)) was dropped on November 30 and is not registered here. If the main-track version of weeks 7 to 10 is confirmed, it is registered in its own dated section before any of its models is measured.
- **What is measured.** Set (a)'s settings at the deepest stage, on clean inputs:
  - the count, raw (P) and under the global rescale (G);
  - the TopK error at k = 16, per-channel standardized (P) and under the global rescale (G);
  - two autoencoder seeds per fit;
  - the clean top-1 accuracy beside each model.

  Each series keeps one pinned sampling, autoencoder recipe and set of recorded metadata. Within a series, each measure's response is the least-squares slope across ε of the values normalized by the series' ε = 0 model, with its 95 percent t interval as section 3 defines it (one model per ε, so two degrees of freedom).
- **The rule for a sign difference.** It applies to each pair, measure and condition.
  - A series has a supported positive sign only if its whole interval lies above zero, a supported negative sign only if it lies below zero, and an unresolved sign otherwise.
  - The two series have **opposite** supported signs only if both intervals exclude zero on opposite sides, and **matching** supported signs only if both exclude zero on the same side.
  - If either interval includes zero, the call is **unresolved**. That is not evidence that the signs are equal.
  - Both conditions are reported, and neither is selected.
  - These are separate directional descriptions. They are not a test of the difference between the slopes, not an equivalence test, and not a familywise 95 percent guarantee.
  - All eight calls are reported with their constituent intervals (two pairs × two measures × two conditions; #81's twelve, less the dropped pair). There is no pooled claim that at least one call is significant.
  - Raw slope magnitudes are not compared across series, whose ε have different units. One checkpoint per ε cannot estimate the spread between training seeds.
- **Predictions.** For the count, the proposal reads Bereska et al.'s complexity-and-capacity account as "Beyond scale: additional factors" stated it on November 7: the larger network moves the response toward a rise at fixed task. The account's other half, that a more complex task moves the response toward a fall at fixed capacity, belongs to the dropped task comparison. There is no directional prediction for the TopK error, and none for the perturbation-model comparison. These are qualitative extrapolations: a shift can occur without crossing zero, so the absence of opposite supported signs does not by itself falsify the predicted movement. That limitation is reported, and no second threshold is set after the results are seen.
- **The TopK late-decline check, before each series' TopK reading** (week 4 B2's comparison, as restated on November 18). Refit the series' lowest and highest ε for 150 epochs only if two things hold: their declines over epochs 41 to 50 differ by more than the seed spread, and the direction of the difference could move R_P's or R_G's interval across zero. Otherwise, record the diagnostic and the reason. The restatement follows two cases the November 8 wording did not name: the ResNet-18 ℓ2 series (#78, whose endpoint declines are equal) and the NCSA baseline (#82, a bias that can only steepen the rise).
- **X6, if Indranil runs it.** The models are Zhang et al.'s released CIFAR-100 checkpoints, trained with and without their class-purity intervention (NCL and CL), measured on the projected features. There is no new training.
  - **Settings.** Both measures, raw, rescaled and standardized, with two autoencoder seeds per fit. The global reference is the CL model's mean norm.
  - **Predictions.** The TopK error, standardized and rescaled, is lower for NCL than for CL. This is a conditional bridge hypothesis: higher class purity does not imply easier sparse reconstruction. The raw TopK error's direction is reported without a prediction, since pure scale can move finite-budget fits. The count has no directional prediction in any condition; NCL minus CL is reported, along with whether the raw difference survives the rescale.
  - **Limits.** The class-consistency values already seen (CL 0.010, NCL 0.115) come from Indranil's archived projected-feature clean-gate experiment on the released predecessor checkpoint pair, under that experiment's stated metric and 5,000-row sample (`scripts/monosemanticity_experiment/project1_toy/real_projected_ncl_20261008/outputs/clean_run_v1/results.json` at commit `e17c3557`, 0.0100 and 0.1147). They are not taken from a published table, and they are not a new X6 outcome or a prospective validation outcome. That checkpoint pair is a predecessor release; it has not been verified as the runs behind the later paper's larger-projector experiments. One checkpoint pair supports description only, and the two autoencoder seeds quantify fitting variation only.
  - **Before X6 runs,** its owner reviews and pins the checkpoint hashes, the projected-feature hook, the sample indices, the pipeline commit, and the autoencoder seeds and settings. The pair is then measured once under that recipe, with no search over layers or settings for a desired sign.
- **X4's rule is not registered:** X4 was dropped on November 30.

**Why.** Week 6 A3 asks for the predictions of weeks 7 to 10 in a dated section committed before any of their models is measured. Mahesh commits it, since Indranil was travelling from November 21. It moved to December 1 on November 30, when the plan for weeks 7 to 10 ("Weeks 7 to 10: plan proposal") was settled. X3's expected readings go into a second dated section, and the main-track version's added models into a third.

**Data seen.**

- **The capacity comparison:** both series were measured and classified before this rule was written. Their counts, TopK errors, late-decline diagnostics and within-series classifications had been seen:
  - the ResNet-50 ℓ2 series in set (a) (PR #54, merge commit `6f114882`, November 9);
  - the ResNet-18 ℓ2 series (PR #78, merge commit `727144b9`, November 18; preliminary, with the dated section of November 16).

  This rule is therefore not prospective for the capacity comparison, as #78's section records. It was taken from #81 as approved and was not changed to fit the signs observed.
- **The perturbation-model comparison:** only its ℓ2 half had been seen, as above. No ℓ∞ model had been loaded or measured. The repository had no ℓ∞ measurement loader. #89 (merged December 5) adds opt-in loading helpers with pinned hashes, but its tests use fabricated files and load no checkpoint. The ℓ∞ checkpoints' published clean accuracies are known.
- **X6:** no effective count or TopK error had been computed for X6. The class-consistency values above had been seen, from that archived experiment and not from the paper.

### December 5, 2026: X3's expected readings (week 8 B1; B, Mahesh; proposed for review; revised December 8)

**What changes.** This section registers X3's constructions, its measurements and each measure's expected reading. X3 reads the count and the TopK error where the geometry is known and the count is below its ceiling. The section is committed before any synthetic set is built. The constructions are implemented in `src/iuha/x3.py` and `scripts/x3/week7_b2/construct.py` at commit `5c9140c4398be3d1467b58749fd632008fd410e9` (branch `mahesh/week7-x3-construct`), with their settings in `config.toml` `[x3]`. Section 11 lists X3's three dictionaries as conventions; the choices below are also conventions, set by X3's owner.

**Revised December 8, 2026,** after Monica's and Indranil's reviews of #92 and #93, and still before any synthetic set was built. Three things changed from the December 5 text, and the expected directions did not. (1) The tight frame keeps each column's own norm (input 3). This replaces a registered convention: Section 11 and the proposal name the nearest equal-norm tight frame. (2) The identity's 5 percent applies to the two-seed mean (the rule for each expectation). (3) Data seen records what the reviews computed on the source dictionary.

- **The source.** P5's stored layer4.1 activations of set (b)'s ε = 0 run 0 (clean inputs, 10,000 test images; SHA-256 `fcdeb675…abff`) and P5's seed-1005 ℓ1 autoencoder (count.py's settings, λ = 0.1, 2,048 atoms; `78d4ebad…b101`). Both are taken from Hugging Face revision `628480bd`, with no new extraction or fit.
  - The dictionary D is the tied decoder, the encoder weight transposed. The codes are z = relu(W x + b).
  - Seed 1005 is used so that the source fit starts from a different initialization than the measurement fits (seeds 1001 and 1002). A measurement fit started where the source fit did could fit x-hat unusually well.
- **The inputs,** each x' = D'z over the atoms that fire on at least one of the 160,000 rows. An atom that never fires adds nothing to any x', and would otherwise change the frame and the drop.
  1. **x-hat:** D' = D, the baseline. Every x' rebuilds the reconstruction rather than x, so every change is read against x-hat.
  2. **Doubled:** D' = 2D. Scale changes; geometry does not.
  3. **Tight frame:** D' is the tight frame reached from D by alternating projection (Tropp et al., 2005) in which every column keeps its own norm in D, with 1,000 iterations at most. One step takes the nearest tight frame with D's total squared norm, and the other scales each column back to its norm in D. It has converged when successive iterates differ by less than 10⁻¹⁰ and its Gram matrix is within 10⁻⁸ of a multiple of the identity (both relative), and the construction stops otherwise.
     - **What it changes.** Only the angles between columns, as the constructed cases' rotation does. Each feature's amplitude in x' is the one it has in x-hat. Among dictionaries with these column norms, a tight frame has the lowest sum of squared inner products between columns.
     - **Whether it exists.** A tight frame with given column norms exists only if the largest squared norm is at most the total squared norm divided by the 512 rows (Casazza et al., 2006). The construction stops if D fails this.
     - **What is recorded.** Its distance from D, its tightness, its frame potential against the tight-frame bound at those norms, the largest change in any column's norm, and the mean squared cosine between columns for D and for the frame, with the Welch bound beside them.
     - **Why it replaces the equal-norm frame.** Section 11 and the proposal name the nearest equal-norm tight frame, and the December 5 text used it. That frame sets every column to one norm (0.883 on D), which also multiplies each feature's amplitude in x' by a factor between 0.73 and 1.47 (Data seen). Its reading would mix the change in overlap with a redistribution of amplitude across features, and nothing registered gives that redistribution's effect on either measure a direction. The norm-keeping frame lowers the overlap less (Data seen), and it matches the proposal's stated aim for this set, "geometry changes, scale does not". Monica raised this in her review of #92, and the convention was changed before any set was built.
  4. **Dropped:** D' is D less a random quarter of its firing columns (seed 2026120501), with their codes. Features are dropped.
  5. **The source x,** reported beside x-hat to show the reconstruction gap. It carries no expectation.
- **The measurements.** Both measures, in all three conditions (raw, global rescale and per-channel standardized), with autoencoder seeds 1001 and 1002:
  - The count uses count.py's `AEConfig` defaults.
  - The TopK error uses topk.py's `TopKConfig` defaults (50 epochs, every fit to the cap), at k in {8, 16, 32}, with k = 16 primary.
  - The rescale's reference is the source x's mean row norm, so every input is rescaled to the same norm.
  - To check the scale–penalty identity directly, the count is also fit on x-hat at λ = 0.05, with the same two seeds.
  - Everything runs on Kaggle T4s with TF32 off, recording the GPU and the PyTorch version.
- **The pipeline check, before any reading.** The count on the source x, raw, at seed 1001 must lie within 5 percent of P5's stored value for that seed (52.366, from the same activations and settings). If it does not, X3 stops until the difference is explained.
- **Expected readings.** Each change is a set's value minus x-hat's in the same measure, condition and seed:

  | Input against x-hat | Count, raw | Count, rescale and standardize | TopK error, all three conditions |
  |---|---|---|---|
  | Doubled | Rises. As the scale–penalty identity (P5) gives, it equals the count on x-hat at λ = 0.05 within 5 percent, on the two-seed mean | Unchanged within 5 percent (the factor of 2 cancels) | Unchanged within 5 percent (as P5's TopK readings, #55) |
  | Tight frame | Falls | Falls | Falls (the constructed cases' table, lower overlap) |
  | Dropped | Falls (the constructed cases' table) | Falls | Falls (the constructed cases' table) |

  - **Why the tight frame's count falls.** Week 6 B2 takes the count's direction under lower overlap from the toy (week 3, B9). There, the adversarial arm had lower fixed-energy interference and a lower count (−0.72 [−1.21, −0.24]). In the toy the lower overlap came with fewer stored features (−4.69), so this direction is an extrapolation, not a consequence of the definitions. The constructed cases' table leaves the count's direction under lower overlap to be measured, because there the count sits at its ceiling (#14).
  - **The rule for each expectation.** With two seeds, no interval is computed. A direction is **met** if the change has the expected sign at both seeds, **not met** if it has the opposite sign at both seeds, and **mixed** otherwise. "Unchanged within 5 percent" is met if the change is within 5 percent of x-hat's value at both seeds. The identity is met if the two-seed mean of the count on the doubled set is within 5 percent of the two-seed mean of the count on x-hat at λ = 0.05; each seed's two counts are reported beside the means.
  - **Why the identity is read on the mean.** At a single seed, P5's own fits sit at the edge of 5 percent. The count at scale 2 against the count at λ = 0.05 is 74.21 against 73.85 at seed 1001 (+0.5 percent) and 73.26 against 77.02 at seed 1002 (−4.9 percent), and 73.74 against 75.44 on their mean (−2.3 percent) (`scripts/set_b/week3_c4/p5_counts.csv`). A miss at one seed could come from fitting variation alone. The 5 percent is a convention, as it was for P5's TopK criterion. Changed on Monica's review of #92. The "unchanged within 5 percent" readings were not raised in review and stay at both seeds.
  - **Reporting.** Every reading is reported with both seeds' values, and a reading that differs from its expectation is reported as registered. This is description of one source model and one dictionary per change, not a test across models.

**Why.** Week 6 B2 and week 8 B1 ask for X3's expected readings in a second dated section, committed before X3 is measured. The first dated section, from #81, is in PR #91. "Weeks 7 to 10: plan proposal" (November 30, revised December 1) states the doubled set's and the dropped set's expectations, and leaves the tight frame's reading to this section.

**Data seen.** No synthetic set had been built on December 5 or on December 8, so no x', and no norm or measure of any x' or of x-hat, had been seen.

- **On December 5,** the construction code had been tested only on small random dictionaries, and its equal-norm frame had been timed on a random 512 × 2,048 dictionary. No firing-atom count had been seen.
- **Before the December 8 revision,** the source dictionary had been examined twice, from P5's source files at revision `628480bd`. Neither check built an x' or computed a measure.
  - Monica, for her review of #92, computed the firing columns (1,055 of 2,048), their norms (0.60 to 1.20; quartiles 0.66 and 1.06; coefficient of variation 0.22) and both frames. The equal-norm frame sets every column to 0.883, takes 147 iterations, and reaches a mean squared cosine between columns of 0.00101, the Welch bound. The norm-keeping frame takes 146 iterations, with tightness error 5.1 × 10⁻¹⁰, relative distance 0.440 from D, and mean squared cosine 0.00123, against 0.00205 for D. A tight frame with D's norms exists: 1.444 ≤ 1.606.
  - Mahesh, on December 8, ran the revised code on the same files and got the same firing columns, norms and norm-keeping frame (1,055; 146 iterations; 5.1 × 10⁻¹⁰; 0.440; 0.00205 and 0.00123). The equal-norm frame was not rerun. The revised code had also been run on two random 512 × 1,055 dictionaries.
  - The frame's convention rests on these norms. The expected directions are those of December 5.
- **Known beforehand** for the same source activations: run 0's C1 values (count 53.98 raw; TopK error 0.0192 rescaled and 0.0206 standardized, k = 16), P5's five counts at λ = 0.1 (52.4 to 56.1, including 55.03 for seed 1005), P5's counts under scale and penalty (#33), and its TopK readings (#55).

### December 15, 2026: set (a)'s earlier stages, with the TopK error on a fixed row sample (week 5 C3, part 2; C, Ashlesha; proposed for review)

**What changes.** Set (a)'s four released ImageNet ResNet-50s (ℓ2 ε 0, 1, 3 and 5) are measured at three earlier stages, layer3, layer2 and layer1, as week 5 C3 asks. The count is computed on every image × position row, as registered. The TopK error is fitted and scored on a fixed sample of 490,000 rows per stage, the row count of layer4, instead of every row. No rule for set (a)'s layer4, for set (b) or for set (c) changes, and nothing already measured is refitted.

**Why a sample.** Every-row TopK is costly at these stages. ResNet-50's layer3 has 1.96 million rows on the 10,000-image subset (1,024 channels at 14 × 14), layer2 7.84 million (512 at 28 × 28) and layer1 31.36 million (256 at 56 × 56), against 490,000 at layer4 (2,048 at 7 × 7). Their activations alone take about 8, 16 and 32 GB of CPU memory as float32 before the fits' own copies. On set (b), TopK on every row at relu took 82 minutes per model on an A100, against about 5 at layer4.1. As the mentor agreed in Slack on November 10, these stages' TopK error is computed on a fixed sample of rows. Set (b)'s earlier stages are not in this section: they are being fitted on every row on NCSA (Indranil; layer3.1, layer2.1 and layer1.1 completed, relu to follow).

**Models, inputs and stages.**
- The four ResNet-50s of week 3 C6, loaded and preprocessed as there: the ordered 10,000-image validation subset (week 3 C5, ImageNet revision `49e2ee26`), resize 256, center crop 224, ImageNet normalization.
- Each stage's output after its last block, as `scripts/set_a/week3_c6/set_a_measure.py --stage` reads it (merged in #71): layer3, layer2 and layer1.

**The sample.** At each stage, 490,000 rows drawn uniformly without replacement from the stage's image × position rows of the clean activations, with seed 0 (`TOPK_ROW_SEED`). Every model at a stage uses the same images and positions, and the same rows serve both conditions, every k and both autoencoder seeds. A stage with no more rows than the sample would use every row; none of the three has.

**Everything else as registered.**
- The count: `count.py` v2 settings (ℓ1 tied autoencoder, λ = 0.1, expansion 4), on every row, in its three conditions (raw, global rescale, standardize), seeds s1 and s2, with `apply_condition` as chunked in #107 (bit for bit the registered v2 output), merged before any layer1 or layer2 count runs; the response compares raw (P) with the global rescale (G).
- The TopK error: `topk.py` v2 with its defaults (expansion 8, batch 4,096, Adam at 5 × 10⁻⁴, AuxK, every fit running all 50 epochs as the November 5 section sets); k = 16 primary, with 8 and 32 as sensitivity readings; per-channel standardized (P) and under the global rescale (G); seeds s1 and s2.
- On the sampled rows: the standardization's per-channel statistics and the rescale's own-norm factor are computed on the sample. The rescale's reference norm is set (a)'s ε = 0 model's mean norm over every row of that stage, as for the count.
- The response: the least-squares slope across ε of the values normalized by the ε = 0 model, with its 95 percent t interval (section 3), for P, G and P − G.
- The TopK late-decline check, as the December 5 section restates it, is applied to each stage's fits before its TopK reading.
- One platform: all four models at all three stages on one GPU type (Colab NVIDIA A100-SXM4-40GB), torch 2.11.0+cu130, TF32 off. Each record names the GPU and the PyTorch version.
- Memory: that runtime has 83 GB of RAM, 81 GB available (`free -g`, December 14). With #107, layer1's count peaks at about 67 GB (activations 32 GB, the float32 output 32 GB, one float64 chunk and the images about 3 GB), so layer1's count, like layer2's and layer3's, is computed on every row.

**Status of the results.** Secondary, like set (b)'s earlier stages (#41): no direction is registered at these stages, so the slopes are reported with their intervals as descriptions, not as within-series outcomes. The TopK error is still falling at the 50-epoch cap, so each stage's slopes are read with the late-decline check.

**Files.** Each sampled TopK result is written to its own file, `topk_<condition>_rows490000.json`, recording the rows drawn, the stage's total rows and the seed. The stage's report goes to `scripts/set_a/week5_c3/set_a_resnet50_<stage>_rows490000.*`. A sampled file neither replaces nor reads an every-row file at the same stage (#71's review ask). One command per stage measures the count on every row and the TopK error on the sample: `set_a_measure.py --stage <stage> --topk-rows 490000`, then the same with `--report`.

**Stopping.** The three stages are fixed. A failed or missing fit is reported as such; a stage is not dropped, and nothing stops early, because of a value seen.

**Data seen.** As known on the day this section is committed.
- Set (a)'s layer4 results for these four models: the count, the TopK error, the norms and the within-series outcomes (week 3 C6, #54), and their robustness readouts (week 5 C3, part 1, #71).
- Set (b)'s earlier stages: the count, the comparison statistic and the activation statistics at relu, layer1.1, layer2.1 and layer3.1 (#41); the relu-channel check (#100); and Indranil's TopK summaries on every row: layer3.1 (#103), with its refit decision open (no outcome is registered at these stages); layer2.1, posted in Slack on December 13 (at k = 16 the error falls 36.1% standardized and 34.4% rescaled); and layer1.1, posted in Slack on December 14 (k = 16: −11.72 [−19.56, −3.88] standardized, −6.45 [−18.95, +6.05] rescaled).
- Set (b)'s every-row TopK fits at relu for the three T4 ε = 0 models, run only to time the stage. They are not part of any result.
- At set (a)'s layer1, layer2 and layer3, no count, norm, activation statistic or TopK value has been computed or seen.

### December 19, 2026: the CIFAR-10 ResNet-50s and the task-complexity comparison (week 9 B0, part 1; B, Mahesh; proposed for review)

**What changes.** This section registers the first of the models the main-track version adds (confirmed on December 6): MadryLab's CIFAR-10 ResNet-50s. With them it restores the task-complexity comparison, which was dropped on November 30 and left out of the December 5 section on the comparisons. No rule for sets (a), (b) or (c) changes, and the sign-call rule of the December 5 section is used as it stands. The full-ε ImageNet series is not registered here. It goes into a separate dated section once its execution code is frozen (#104), and none of its models is measured before that section is merged.

- **The series.** MadryLab's released CIFAR-10 ResNet-50s from the robustness library, trained under ℓ2 attacks at ε 0, 0.25, 0.5 and 1.0, one model per ε. There is no new training. The loader and the four files' SHA-256 pins are Ashlesha's (#101, merged December 14: `scripts/set_a/week9_cifar10_resnet50/cifar10_resnet50.py` and `checkpoints.json`). A file is loaded only after its hash matches its pin.
- **The comparison.** Task complexity: this series against set (a)'s ImageNet ResNet-50 ℓ2 series (ε 0, 1, 3 and 5). The plan treats the two as differing in the task. They also differ in input resolution, in the network's stem, in the number of rows at the deepest stage (160,000 against 490,000) and in the ε grid. So the radii are not paired and raw slope magnitudes are not compared, as the sign-call rule already states.
- **What is measured.** As the December 5 section sets for the other comparisons, with set (a)'s settings at the deepest stage, on clean inputs:
  - the count, raw (P) and under the global rescale (G), with `count.py` v2 settings and `apply_condition` as chunked in #107 (bit for bit the registered v2 output);
  - the TopK error at k = 16, per-channel standardized (P) and under the global rescale (G), with `topk.py` v2 and its defaults, every fit running all 50 epochs; k = 8 and 32 are sensitivity readings, as in set (a);
  - two autoencoder seeds per fit;
  - the clean top-1 accuracy beside each model.

  The global rescale's reference is the mean activation row norm of this series' own ε = 0 model. The series' response is the least-squares slope across ε of the values normalized by its ε = 0 model, with its 95 percent t interval on two degrees of freedom (section 3).
- **The inputs.** The 10,000 CIFAR-10 test images, which is set (a)'s subset size, so no images are sampled. They are preprocessed as the loader does it: the library's CIFAR-10 mean and standard deviation, with no resizing. The stage is layer4, 2,048 channels at 4 × 4 positions, so 160,000 rows, all of them used by both measures.
- **The loader check.** Each checkpoint's clean accuracy must lie within 1 point of its published value (week 7's convention). A series that fails is not measured until its loader is fixed.
- **One platform.** All four models are measured on a Colab A100 recorded as `NVIDIA A100-SXM4-40GB`, with PyTorch 2.11.0+cu130 and TF32 off. That is the card of set (a)'s earlier stages under the December 15 section, confirmed with Ashlesha on December 19, before this section was opened for review. It is not the 80GB card (`NVIDIA A100-SXM4-80GB`) on which set (a)'s ImageNet ResNet-50 series (#54) and the ℓ∞ series (#96) were measured, so the two series of this comparison come from different A100 variants. Each series is on one GPU type, and the sign-call rule reads each series' own sign. Each record names the GPU and the PyTorch version. A model on another GPU type, the 80GB card included, is not measured.
- **The rule.** The sign-call rule of the December 5 section, applied to this pair for each measure and condition. That adds four calls to its eight, which gives the twelve of #81's input. All four are reported with their intervals.
- **Prediction.** For the count, the proposal reads Bereska et al.'s complexity-and-capacity account as "Beyond scale: additional factors" stated it on November 7: the more complex task moves the response toward a fall at fixed capacity. Here that means the ImageNet series' count response lies toward a fall relative to the CIFAR-10 series'. There is no directional prediction for the TopK error. As in the December 5 section, this is a qualitative extrapolation: a shift can occur without crossing zero, so the absence of opposite supported signs does not by itself falsify it, and no second threshold is set after the results are seen.
- **The TopK late-decline check** is run on this series' fits before its TopK reading, as the December 5 section restates it. The ε = 0 and ε = 1.0 models are refit for 150 epochs only if two things hold: their declines over epochs 41 to 50 differ by more than the seed spread, and the direction of the difference could move R_P's or R_G's interval across zero. Otherwise the diagnostic and the reason are recorded.
- **Stopping.** The four models and the stage are fixed. A failed or missing fit is reported as such, and nothing stops early on a favorable sign.

**Why.** Week 9 B0 asks for a third dated section, committed before any of the added models is measured. "Weeks 7 to 10: plan proposal" (November 30, revised December 1) restores the task-complexity step through the CIFAR-10 ResNet-50s. This part is committed ahead of the full-ε part, as Monica asked on December 18, so that the four models can be measured while the full-ε execution code is still in review. The two parts share no model, platform or reference.

**Data seen.** As known on the day this section is committed.

- **The ImageNet half of the comparison.** Set (a)'s ImageNet ResNet-50 ℓ2 series had been measured and classified (PR #54, merge commit `6f114882`, November 9), so its counts, TopK errors and within-series outcome were known. The comparison is not prospective for that half. The prediction's wording was taken from the proposal as written before, not fitted to those signs.
- **The other comparisons.** The eight sign calls of the December 5 section had been made and reported (#96, merged December 13, `scripts/set_a/week7_linf/sign_calls.md`, with their figures in #99): none opposite, two matching and six unresolved. The capacity comparison, which the same account predicts, was unresolved for both measures in both conditions.
- **Other stages and sets.** Set (a)'s layer3, layer2 and layer1 had been fitted under the December 15 section. Their late-decline diagnostics and the intervals of their 50-epoch TopK slopes at k = 16 had been posted in the team channel (December 15 and 16); every one of those intervals includes zero. Set (b)'s results on CIFAR-10 ResNet-18s under ℓ∞ training were known, with its earlier stages' counts (#41) and TopK reports (#103, #109, #111 and #112, in review). Those models differ from this series in architecture, perturbation model and training recipe. None of these enters this comparison.
- **The four CIFAR-10 ResNet-50s.** The checkpoints had been loaded and their clean accuracies measured (#101, December 13): 95.25, 92.77, 90.83 and 81.62 percent, each equal to its published value. That check ran on a CPU and is the loader check, not a measurement. No activation had been extracted from them, and no count, norm or TopK value computed. No branch of the repository held one (checked December 19).
  - **Ashlesha** (December 13): #101's accuracy check ran on her laptop's CPU and is the loader check, not a measurement; the loader extracts no activations and runs no fits (#101).
  - **Monica** (December 13): has seen their clean accuracies in #101.
  - **Mahesh** (December 14): has seen their clean accuracies in #101, with no activations measured from them.
