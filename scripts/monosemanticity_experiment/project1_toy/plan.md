# Project 1 toy experiments: living research record

## 7 October — calibration-aware prediction and completion of the interrupted learned-image fixture

- The Project 1 question is unchanged: when does sharing's clean advantage reverse under corruption? No new ResNet pair search or final-evaluation use occurred. The separate Claude repair_v3 crossing pilot remains inconclusive.
- Derived the conditional finite-sample coefficient for CAL-fitted biases evaluated on independent P images. Regular sharing outputs retain their open-gate coefficient; mono's kink coefficient uses the CAL-selected bias scale and P activation fraction. This corrects the earlier overbroad envelope-theorem objection. No novelty claim is made for Gaussian moments or the local-policy repair.
- Independently evaluated the existing three pairs at decreasing code noise with derivative-refined bias fits. At sigma=3e-5, predicted/observed coefficients agree to about 1.5e-7 absolute. Larger noise shows substantial gate-regime effects; local slope extrapolation is insufficient for the finite crossing. Code, raw numbers and plot: claude_agen_review_bygpt/calibration_boundary_check.py and calibration_boundary_results.json.
- Resumed the already trained, prospectively reviewed controlled learned-image fixture, without retraining or new settings. Its train/calibration gates were already passed. Fitted actual continuous-score compressors against planted labels, used both mono orientations, resolved calibration gaps and froze parameter-bound sign predictions before held-out inference. Predicted clean/noisy intervals were [-.00457085,-.00257802] and [.00430211,.00654786].
- Actual held-out differences were -.00357219308 at sigma=0 and +.00542582972 at sigma=.30: the ordering reversed and both predictions contained the observations. BUT test recovery RMS .00120416846 exceeded the predeclared .0005 limit. The protocol verdict is failed recovery gate, not success. No thresholds changed and no failed samples dropped.
- The coupling theorem using actual measured test recovery still resolves both finite-record signs. This conditional statement does not retroactively pass the prospective gate or establish population/native-network/critical-exponent transfer. Independent saved-result risk verification agrees within 1.65e-17; background disjointness and state balance checked.
- Full assumptions, coefficient derivation, existing coupling proof and the mixed controlled-image result are integrated into the existing derivations PDF and editable source, Sections 8.31--8.33. Original Claude files and experiment archives remain unchanged. New completion records, raw test images/scores, code, predictions, failure and plots: claude_agen_review_bygpt/controlled_image_completion_v1/.
- Stopping decision: stop these fixtures; no repair/retraining/pair search to manufacture a pass. The evidence supports the conditional local law and a controlled learned-image reversal with an applicability failure. It is not a completed main-track contribution. The next paper-critical issue is a quantitative finite-noise boundary with gate-change control and an independently justified transfer domain; more sign observations alone do not resolve it.

## 6 October 2026 — symmetric critical calibration completed

- The12 prescribed endpoint comparisons all meet the saved numerical global-loss gap targets. Sharing beats mono at every lower critical bracket; mono beats sharing at every upper bracket.
- An independent90-digit checker verified56 hashes,48 feature ledgers and3,944 interval nodes, exterior bounds, partition coverage, weighted model gaps and all12 difference signs. Maximum recomputation discrepancy3.75e-63. This is a numerical high-precision audit, not directed-rounding certification.
- Only the six successful brackets were bisected. All bisections stopped at an ambiguous midpoint with unchanged loss-gap targets; all histories and feature ledgers remain saved. The final two scaled brackets are[1.308447,1.323901], containing the derived calibrated coefficient1.31874985. The .0025 bracket is wider; do not label its midpoint as a precise crossing.
- Full derivations, global strip proof, finite frozen maps, curvature bounds and calibrated brackets are in sections8.12–8.19 of the existing PDF. The companion source remains local; public upload excludes LaTeX.
- Next prescribed broader arm is n8/m4 clean training and the fixed-geometry support-bound test; no new architecture or frequency search.

## 6 October 2026 — prescribed frozen phase map completed

- Question: validate the critical noise boundary for six fixed distances below the clean storage transition, using the same reconstruction outcome throughout.
- Exact global geometry is now supplied by the finite-strip proof in joint_phase_theory_2026-10-06/global_strip_certificate.tex. Its unique cubic root was bracketed with exact Q(sqrt5) arithmetic in clean_global_certificate_v1; all six saved numeric roots lie within their exact brackets. No probability was replaced by a nearby rational.
- Frozen run: 732 saved population MSE rows (zero plus121 positive noise levels per geometry),70-digit arithmetic, all726 adjacent intervals retained. Five of six cases have two detected sign brackets. Epsilon=.02 has no detected bracket; no global root-absence claim follows.
- The first detected crossing divided by epsilon^(3/2) approaches the derived1.98355848 coefficient; the smallest prescribed case yields1.97880130. No fitted exponent, extra frequency, or favorable noise-point search was used.
- Three fixed case/grid points were independently checked by direct quadrature for both comparators; maximum absolute discrepancy2.78e-17. Hashes and full output are retained.
- The original frozen run records global certification as pending because that was its execution status. The later clean_global_certificate_v1 adds the proof without rewriting the original result.
- Next: the12 prescribed symmetric bias-calibration comparisons, using reviewed70-digit numerical global-loss bounds and declared1e-40 slack. This is the existing plan's second policy, not a new experimental family.

## Purpose and scope

This file is the shared record of why an experiment is run, what is fixed before it,
what was actually observed, and what follows from those observations. Append dated
entries instead of rewriting inconvenient results. Preserve every run and all seeds.
An analysis change must be identified as a change, with its reason, and must not
replace the original output. The present experiment tests Project 1 only.

**Workflow rule:** no unguided exploration. An extension needs a specific question,
the smallest useful test, and a stopping criterion. No language model, diffusion
model, recursive training, symbolic regression, or large parameter search in this run.

## Broader organizing research question — explicitly adopted 6 October 2026

**Can we derive a joint feature-storage and robustness phase diagram that
recovers compatible known clean-storage phases at zero noise and extends them
to monosemantic-versus-superposed reconstruction-risk boundaries as feature
frequency, importance, compression and noise vary?**

This is the broader Project 1 question and organizing goal. It couples two
predictions within a declared model: what geometry clean training selects,
and where that selected geometry has lower corrupted reconstruction risk than
the matched mono comparator. The focused boundary question below is the
tractable route into this broader goal, not a replacement for it.

The comparison remains `R_super - R_mono`, with one declared reconstruction
outcome, matched width/energy, all discarded-concept losses included, and
separately specified frozen-bias and symmetric-calibration policies. A joint
diagram must distinguish a change in which concepts are stored from a change
in which representation has lower risk.

### Additional mathematics required for the broader goal

1. **Training-selected geometry:** Extend the restricted clean-selection
   results to the parameter family whose phase diagram we actually claim.
   Existing fixed-geometry formulas and selected two-feature optima do not
   solve arbitrary importance ratios or feature-to-dimension ratios.
2. **Robustness boundary:** Compose the selected geometry with the declared
   corrupted reconstruction risk and characterize its zero-difference boundary
   against mono, analytically or through an informative proved bound. Two noisy
   comparison points establish a reversal in one case, not a general boundary.
   The detection-error crossing theorem must not be substituted for this MSE
   boundary.
3. **Recovery of prior special cases:** Identify compatible earlier results,
   match their assumptions/objectives, and show how the broader result reduces
   to them. Our current model does not automatically contain all results of
   Elhage, Zhang or Scherlis; calling the outcome a generalization requires
   the corresponding mathematical reduction.

**Execution rule:** Reuse the existing clean-selection and Gaussian-risk
derivations. First resolve the frequency/noise boundary in the analytically
controlled family; add importance or load only when needed for a specific
claimed extension. Larger-toy and real-model validation can proceed with
prespecified tests, but cannot replace the missing mathematics. General
arbitrary-load theory remains a stretch target until tractability is shown.
This scope statement adds no new theorem or experiment; every subsequent
derivation must also enter the existing companion derivation PDF.

## Current Project 1 question and contribution target — 6 October 2026

This section states the current paper-level target. The protocols and dated
entries below remain historical records; their outputs and unfavorable findings
are not replaced by this clarification. No new experiment or derivation was
performed for this scope update.

- **Our project question:** For representations selected by clean training,
  where is the boundary between monosemanticity and superposition giving lower
  corrupted reconstruction error, and how does it depend on feature frequency,
  importance, compression and noise? The central deliverable is a predictive
  phase diagram of `R_super - R_mono`: positive favors mono, negative favors
  sharing, and zero marks their risk-equality boundary. Feature-storage
  transitions and risk-equality boundaries must be distinguished.
- **Comparison definition:** Use the same declared weighted reconstruction
  MSE for both representations, with matched code width and encoder energy.
  Include the reconstruction loss of concepts omitted by the mono comparator.
  Specify whether decoder biases remain clean-trained or receive symmetric
  noisy-distribution calibration; these are separate risk diagrams, not
  interchangeable measurements. Gaussian code corruption is the current
  controlled setting, not an adversarial or AI-safety guarantee.
- **Related prior results:** Elhage studies clean sparsity/importance-dependent
  storage and superposition phases. Scherlis derives capacity-allocation
  phases in a different solvable model. Zhang's motivating ICLR paper studies
  clean/noisy performance tradeoffs empirically and compares specified mono/poly
  representations theoretically. Later work connects interference, adversarial
  vulnerability and feature retention. The existence of phases or a clean/noisy
  reversal is therefore not our claimed discovery. Exact assumptions and
  reading limits are in `paper_decision_2026-10-06/exact_claim_comparison.md`.
- **Our targeted addition:** Link clean training's selected geometry to the
  same operational corrupted risk and a predicted boundary, with equal-resource
  and decoder-calibration controls. The controls support the phase diagram;
  a single calibrated reversal does not replace it or establish novelty.
- **Completed evidence:** Exact global clean-selection results in restricted
  two-feature settings, a fixed-importance clean storage transition, corrupted
  risk calculations and a dense clean/noisy MSE reversal that survives symmetric
  oracle bias calibration. The separate at-least-two-crossing detection result
  is valid for its specified decoder but is not the same reconstruction-MSE
  diagram. Independent checks and adverse training outcomes are retained.
- **Still required:** A boundary or informative bound across meaningful
  parameter changes, verification of its predictions in a controlled larger
  toy, and one bounded real-representation mechanism test. The full arbitrary-
  load/importance boundary and a strong main-track contribution are not complete.

### Focused contribution versus a genuine generalization

- **Why a sharp dagger:** The immediate missing link is specific: a predictive
  robustness boundary grounded in the geometry actually selected by training,
  rather than another observation that mono helps under noise. This is a
  focused contribution target, not a statement that existing results were weak
  or that our contribution has already been established.
- **Why the current result is not a superset:** Our Bernoulli features, fixed
  energy, tied-ReLU reconstruction and Gaussian code-noise outcome do not
  automatically contain Zhang's classification/separability theory or Scherlis's
  quadratic model. Different assumptions plus additional experiments do not
  prove a mathematical generalization of those results.
- **Broader question we can target:** Can a common, explicitly specified model
  yield a joint feature-storage and robustness phase diagram, recovering
  compatible published clean-storage results in the zero-noise limit and
  extending them to predicted mono-versus-sharing risk boundaries under noise,
  as feature frequency, importance and compression vary?
- **What would justify calling it a superset:** Identify the particular prior
  results being generalized; match their assumptions, objectives and outcomes;
  demonstrate their recovery as special cases; and derive a new regime or
  boundary from the broader result. This can generalize selected compatible
  results, not all existing architectures, tasks or robustness notions.
- **Time-bounded execution:** Keep the joint diagram as the organizing question.
  Start with the existing analytically controlled frequency/noise family at
  fixed load and declared importance. Each necessary extension must resolve a
  missing boundary prediction, with a prespecified minimal test and stopping
  rule. Arbitrary-load or architecture generalization remains a stretch target;
  do not restart the project or launch unrelated toy families to claim breadth.

## Background and motivation

The research direction starts from *Beyond Interpretability: The Gains of Feature
Monosemanticity on Model Robustness* (arXiv:2410.21331; ICLR 2025). That paper motivates
asking whether more interpretable representations can also improve robustness. Its
different experiments use different robustness definitions; it does not establish
a universal adversarial guarantee or the general phase diagram we seek.

Our Project 1 question is more specific: when does representing additional concepts
in a limited space help prediction, and when do interference and corruption make it
costly? The research notes derive exact risks for specified small geometries and a
general upper bound conditional on a dictionary. They do **not** yet characterize
the geometry selected by nonlinear training for arbitrary sparsity and load.

The references for this implementation are Sections 13–18 of
`../output/overleaf/monosemanticity_notes/main.tex`, especially the exact pair risks,
the finite-state detection risk, and the independent-feature interference bound.
Existing independent numerical checks are in `../research_notes/verify_additional.py`.
Those checks verify identities; the new experiment additionally trains an encoder.

## Concepts, model and measurement

Each input b has n independently generated binary concepts, b_i ~ Bernoulli(p).
The concepts are known variables rather than labels inferred from natural data.
For example, a variable could mean wheel present, but no image renderer is used.
All concept importances I_i are 1 in this first experiment. Sparsity s = 1-p.

The encoder stores h = W b in m dimensions. Its tied decoder returns
ReLU(W^T h + beta). We minimize the exact population weighted reconstruction MSE
over all 2^n binary states, with each state's actual Bernoulli probability. We
constrain sum(W^2) = m by projecting the encoder after each Adam update. This is
projected Adam, not a proof of optimality. Decoder biases are unconstrained.

At evaluation time only, h_noisy = W b + sigma*epsilon, epsilon ~ N(0,I_m).
This is **ordinary Gaussian corruption in the code**, not a pixel perturbation,
worst-case attack, training-label noise, safety evaluation, or recursive training.

Let G=W^T W, d_i=G_ii, and z_i=w_i^T h_noisy. We evaluate two distinct detectors:

1. **Matched midpoint detector (the mathematical object):** predict presence when
   z_i > theta_i, theta_i=sum(j!=i)G_ij*p + d_i/2. The true p is supplied, making
   this an oracle-calibrated toy detector, not a learned real-world threshold.
2. **Trained decoder:** predict presence when ReLU(z_i+beta_i) > 0.5, equivalently
   z_i > 0.5-beta_i. Reconstruction MSE also uses the decoder's continuous output.

For either fixed threshold, exact detection error is computed by summing all states
and integrating the one-dimensional projected Gaussian analytically. For sigma>0
and d_i>0, e_i=sum_b P(b)*Phi(-(2b_i-1)*(G_i b-theta_i)/(sigma*sqrt(d_i))).
At sigma=0 we use the stated strict > decision rule directly. At exactly zero
encoder columns the score is deterministic, so use its actual constant decision,
never divide by zero. The matched detector returns absent for a zero column here
(all tested p<=0.5). No column is dropped merely because its norm is small.

For the matched detector only, V_i=sum(j!=i)G_ij^2*p*(1-p) and
B_i=max(j!=i)|G_ij| give the bound
e_i <= exp(-d_i^2 / (8*(V_i + sigma^2*d_i + B_i*d_i/6))).
This is a sufficient upper bound; it may be loose or uninformative. For zero columns
we record the trivial bound 1 and flag the degeneracy. A Gaussian-CDF calculation
can be exact even when a bound is loose. Agreement of the exact risk with simulation
does not alone establish a novel explanation of learned geometry.

## Questions and hypotheses fixed before the run

**Q1: solved pair check.** Do independently generated Gaussian-corruption samples
match the closed-form risks of the two-concept/one-dimension codes? Does the
equal-energy comparison reproduce the analytic risk crossing? A failed formula
check is an implementation or derivation problem, not evidence for the mechanism.

**Q2: learned dictionary check.** Given a trained eight-concept/four-dimension W,
does the exact state-mixture calculation predict observed matched-detector errors?
Does the interference bound upper-bound the exact errors? The same exact mixture
also predicts the trained decoder, using its different threshold.

**Q3: robustness tradeoff in the learned toy.** Can the trained unrestricted code
beat a restricted mono code on clean reconstruction/detection, and lose that
advantage under corruption? This is a hypothesis, not an expected success condition.
We report both detectors even if they disagree. Sparse inputs may favor superposition,
but no seed or activation frequency is guaranteed to do so.

The restricted baseline explicitly stores the first four concepts on orthogonal
unit directions and omits the other four (symmetry makes the choice arbitrary for
equal p and I). It has the same dimensions and total encoder energy as the learned
code. Its decoder reconstructs stored concepts exactly and omitted concepts by
their population mean p. Its clean reconstruction risk is (n-m)*p*(1-p).
Presence decisions for omitted concepts are absent at the fixed 0.5 threshold.
This is an ideal, known-concept baseline within a specified family; it is not an
optimality claim among all encoders or a model trained with identical optimization.

## Prespecified settings (2026-10-05, before executing experiments)

| Item | Setting |
|---|---|
| Pair codes | W=[a,-a] versus [1,0] or [0,1]; equal frequencies and importance |
| Pair detector | Uncentered threshold d_i/2, as in the solved pair; distinct from the centered matched detector used for the trained toy |
| Pair amplitude controls | a=1/sqrt(2), equal total encoder energy; a=1, unequal-energy diagnostic |
| Pair activation rates | 0.05, 0.20, 0.50 |
| Pair noise levels | 0, 0.05, 0.30, 0.80 |
| Pair simulation size | 100,000 inputs per activation rate, shared across codes/noise levels |
| Trained toy | n=8 concepts, m=4 dimensions; total encoder energy 4 |
| Trained activation rates | 0.05, 0.15, 0.30, 0.50 |
| Training initialization seeds | 0, 1, 2, all retained |
| Training objective | Exact population sum over 256 states; unit importance |
| Initialization | Normal encoder rescaled to prescribed energy; zero decoder biases |
| Optimizer | Projected Adam, learning rate 0.01, betas 0.9/0.999, epsilon 1e-8 |
| Training duration | Exactly 4,000 steps; final iterate, no best-checkpoint selection |
| Training precision/runtime | float64, CPU NumPy; one BLAS thread when supported |
| Trained-test noise levels | 0, 0.05, 0.15, 0.30, 0.60 |
| Test simulation size | 50,000 inputs per (activation rate, initialization seed) |
| Evaluation seeds | Separate from initialization; saved explicitly in each run |
| Reuse of test samples | Same inputs and standard Gaussian noise for both models and all sigma at a setting |
| Convergence diagnostic | Last-100-step mean loss versus preceding-100-step mean; abs difference <=1e-5 |
| Weak-column descriptive cutoff | d_i < 0.01*(encoder energy/n); not a drop rule |
| Primary comparison | Learned minus restricted-mono risk, with both detector thresholds reported |

Monte Carlo errors are binary per feature. Save exact and measured errors, false
positive and false negative rates, Wilson 95% intervals, standardized residuals,
and paired differences using common samples. Wilson intervals are marginal, not
simultaneous. A separate familywise Hoeffding tolerance uses alpha=0.001 and a
conservative cap of 5,000 feature comparisons. No independence across features or
noise settings is assumed for the union bound. Error plots retain all seeds.

## Checks required before training

- Analytic reconstruction gradient agrees with finite differences away from ReLU kinks.
- Pair closed forms agree with independent state enumeration, including clean inputs.
- Encoder energy projection is correct and zero-column evaluation is defined.
- General bound is checked against exact risk for independent binary states.
- All finite calculations are saved; failure messages and exit status are retained.

## Artifacts and reproducibility policy

`run_experiments.py` reads `config.json` and writes to a **new** timestamped run folder
under `runs/`. It refuses to overwrite a run. Each run records its configuration,
pre-run plan snapshot, code copies, environment, start/end time, checks, checkpoints,
training traces, per-feature CSVs, paired comparisons, and plot files. Raw test inputs,
standard noise, and binary predictions are saved as compressed NumPy archives (binary
predictions packed without changing the values). No failed seed may be silently removed.
The final manifest stores SHA-256 hashes. Results come from code, not hand-edited tables.

The code uses NumPy/SciPy/Matplotlib, which are already available here; it does not
require PyTorch. Exact population training isolates representation optimization from
finite training-sample variability. It is consequently not a realistic finite-data
training experiment; that limitation is intentional and must remain explicit.

## Stopping criteria and next decision

Run only the pair check and the 12 trained settings. Stop after saving and reviewing
them. If a required check fails, diagnose that specific failure before interpreting
results. If optimization fails the convergence diagnostic, mark that run as such;
do not select a nicer seed or extend training without a new logged protocol.

If exact risks agree with simulation but the bound is loose, report that rather than
claiming a sharp empirical phase boundary. If trained codes do not show the proposed
tradeoff, report the negative result and inspect loss, geometry, and detector thresholds
before proposing any extension. If the first learned test works, the next focused
experiment is changing concept load with the same code and energy controls. Importance
decay and a single real-model transfer are later decisions. Project 2 is not run here.

## Execution log

- 2026-10-05: Protocol written before execution. No experiment outcomes available yet.

## Observations and interpretation

Pending execution. Append measured outcomes and limitations here after reading the
generated artifacts; do not replace the protocol above with retrospective hypotheses.

### 2026-10-05 — Protocol v1 completed and audited

The text above was recorded before execution and is retained as the protocol.
This entry was appended after examining the saved outputs. Full measurements:

- [Generated results](runs/protocol_v1_2026-10-05/results.md).
- [Post-run review and corrected plots](reviews/protocol_v1_2026-10-05/review.md).
- [Training settings and outcomes](runs/protocol_v1_2026-10-05/training_summary.csv).
- [Every feature, model, detector and noise level](runs/protocol_v1_2026-10-05/trained_feature_metrics.csv).
- [Paired comparisons](runs/protocol_v1_2026-10-05/paired_comparisons.csv).
- [Full reproduction audit](audits/protocol_v1_2026-10-05.json).

**Executed:** the 24 pair settings (3 activation rates x 2 amplitudes x 4 noise
levels, each comparing two codes), and all 12 learned settings (4 activation rates
x 3 initialization seeds). No training seed was omitted or replaced. The primary
runner completed in about 17.6 seconds in the recorded CPU environment, excluding
the subsequent reproduction audit and post-run review.

**Checks and reproducibility:** the tied gradient's finite-difference relative
difference was 1.36e-10. Pair closed forms and independently enumerated risks agreed
to 1.11e-16. Across 1,920 trained-model/baseline feature comparisons the largest
absolute Monte Carlo-minus-exact error was 0.00599949; the analogous pair maximum
was 0.00233758. Both were within the prespecified familywise Hoeffding tolerance,
with zero failures. There were no observed violations of the matched-detector
bound. The audit verified 143 artifact hashes, replayed 105,600,000 binary predictions,
and repeated all 12 trainings. Saved weights, biases and training traces reproduced
exactly in this environment (maximum difference 0). This is reproducibility of the
implementation, not independent confirmation of novelty or a real-model result.

**Clean reconstruction:** every learned final iterate had lower clean population
reconstruction MSE than the restricted mono baseline. Example ranges across all
three seeds are 0.109217–0.109264 versus 0.190000 at p=0.05, and 0.979962–0.981213
versus 1.000000 at p=0.50. The advantage is small in the latter regime. These are
sum-of-feature squared errors, distinct from presence-detection errors.

**Detection tradeoff:** at p=0.05, 0.15 and 0.30, all seeds favor the learned code
on clean detection and favor the restricted mono baseline at sigma=0.60, for both
detectors. At sigma=0.30 the two detectors disagree: the matched detector favors
mono while the trained decoder favors the learned code at those activation rates.
Thus the decoder and its threshold materially affect the apparent boundary.
At p=0.50, every tested noise level favors the learned code for every seed and both
detectors. We did not observe a reversal in this dense-input regime within the
tested range; the result cannot be summarized as superposition always hurting
robustness. Nor did we measure a continuous learned-code crossing by sweeping
additional noise values: this run only contains the five specified noise levels.

**Exact fixed-pair crossing:** at p=0.20 the equal-energy crossing is sigma=0.279938913.
The unequal-energy diagnostic (pair energy 2 versus mono energy 1) crosses at
sigma=0.658349502. These roots are from exact specified-code risks and are not
boundaries for an arbitrary trained model. The energy control changes the comparison
substantially and must remain explicit.

**Rare-concept caution:** small unconditional error does not mean the concept is
reliably detected when present. For the learned decoder at p=0.05 and sigma=0.30,
the mean exact false-positive rate is 0.01232832 and false-negative rate is
0.47521680 (averaged over all concepts and seeds). Its favorable total error against
mono at that setting does not mean it retains high recall. The matched detector's
rates at the same setting are 0.13722551 and 0.13534086. Both are reported; neither
is designated the preferred detector retrospectively.

**Bound limitation:** the learned-feature bound-minus-exact-risk slack is between
0.354057 and 0.638304, with median 0.588103 probability units. The bound is valid
in these tests but too loose to locate the observed tradeoff sharply. We should
not claim that this numerical run confirms a tight bound or the original broad
phase-diagram objective.

**Optimization limitation:** 6/12 runs failed the fixed loss-stability diagnostic:
p=0.15 seed 0; p=0.30 seeds 0 and 2; p=0.50 seeds 0, 1 and 2. Some failures are
small and all outcomes are retained, but none should be called proven converged
or globally optimal. Both recent loss changes and final gradient norms are saved.

**Descriptive geometry inspection (post-run, not a preregistered hypothesis test):**
the three lower activation rates show approximately four mutual antipodal pairs,
while the p=0.50 geometry is less pair-specific. Actual cosine summaries for all
seeds are in `reviews/protocol_v1_2026-10-05/geometry_review.json`. This connects the
trained toy to the solved pair family descriptively; it does not prove that the
pair family is globally optimal or that natural-model concepts have this geometry.

**Presentation error and correction:** visual review found that the original
shared-axis risk plot clipped some high-noise curves above approximately 0.30.
The cause was setting only the lower y limit repeatedly before all panels were
plotted. The original plot, code snapshot and numerical outputs remain unchanged.
The corrected view sets a global upper limit after considering every exact and
displayed Monte Carlo value. Use
[the corrected risk plot](reviews/protocol_v1_2026-10-05/plots/learned_vs_mono_risk.png).
The separate review records the repair, including the first failed plotting attempt
caused by a missing parent directory. No measurement was altered for this correction.
An optional NumPy environment-report warning about missing PyYAML did not affect
training or evaluations; no package was installed to silence it.
The current reproduction README specifies Python 3.12 or later after checking the
installed packages' metadata (the pinned SciPy version requires Python >=3.12).
The archived pre-run README's Python 3.11 statement was too broad; this is a
documentation correction, and the actual run used Python 3.12.14 as recorded.

**Conclusion:** the initial toy implementation works, and some regimes show a
noise-dependent tradeoff against the specified mono control. This is not yet the
full sparsity/load/importance phase diagram, a novel theorem on trained geometry,
a real-model validation, or a guarantee of conference acceptance. Detector-dependent
results, the dense-input outcome, loose bounds, and optimization limitations are
part of the result, not material to suppress.

### Next focused plan — proposed, not executed

1. Inspect and resolve optimizer stability with a separately logged, fixed protocol
   applied to all original settings. A smaller or scheduled learning rate is a
   candidate numerical repair; it must be chosen before that run and evaluated by
   reconstruction/convergence diagnostics rather than a preferred robustness result.
   Preserve protocol v1 and compare all seeds. No automatic additional sweep now.
2. Once that check is adequate, vary feature load using this same model family.
   Specify which capacity and energy quantities are held fixed before executing.
   This directly tests a missing axis of Project 1; no new model family is needed.
3. Use the resulting mechanism to select one small real-model demonstration.
   Diffusion, LLMs and recursive training remain unexecuted in this initial stage.

### 2026-10-05 — Direct related-work check: Toy Models of Superposition

Read [Elhage et al. (2022), Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html).
This is the source of the tied encoder/ReLU-decoder family already used in the
research notes and this experiment. It studies sparse inputs, importance, feature
packing, geometric arrangements (including antipodal pairs), and phase changes.
It also contains actual toy adversarial experiments and analytically constructed
feature attacks. Neither antipodal geometry nor a generic superposition/robustness
connection should be presented as a new discovery in protocol v1.

There is a direct metric identity for every stored feature: their feature
dimensionality D_i = ||w_i||^2 / sum_j (normalized(w_i)^T w_j)^2 equals
G_ii^2 / sum_j G_ij^2 = M_i^2. Thus our alignment M is the square root of an
existing feature-dimensionality measure, not a newly invented geometric statistic.
At exactly zero columns our ratio is undefined; a separate convention for absent
features must not be confused with this stored-feature identity.

The protocols are not identical: their active feature amplitudes are continuous
uniform values on [0,1], while protocol v1 uses binary amplitudes; v1 enforces a
fixed total encoder energy and evaluates isotropic Gaussian noise in code space.
Their adversarial experiment perturbs feature inputs. Therefore protocol v1 is an
adaptation, not a full replication or a validation of their adversarial results.

This reading narrows the novelty claim without changing the project direction:
a contribution must establish a specific new quantitative result, such as a
resource-controlled corruption-risk boundary with stated decoder and distribution
assumptions, and show more than known feature packing. Such novelty remains
unverified. The reading does not justify new training runs or rebuilding the model;
the next focused task remains checking optimizer stability before extending load.

### 2026-10-06 — Broader novelty audit and focused derivation–training bridge

The user authorized updates to this living record after the literature audit.
The separate audit is [novelty_audit.md](literature_review/novelty_audit.md), with
[search coverage](literature_review/search_ledger.md) and an
[archived source index](literature_review/source_index.md). It finds substantial
prior coverage of the superposition/noise tradeoff, capacity phases, the squared
alignment metric, and generic sparse-interference/noise bounds. The complete
nonlinear learned-geometry boundary has neither been identified as solved in the
inspected literature nor established by this project. Its novelty remains to be
demonstrated, rather than presumed.

This does not change the Project 1 direction: mathematics -> controlled toy
validation -> eventual real-model transfer, building from monosemanticity.
It sharpens the next question to the missing link from the clean training
objective to geometry and then to corrupted detection risk. The earlier proposed
eight-feature optimizer repair and load sweep remain unexecuted; the smaller
two-feature check takes precedence because it can directly test the derivation
without widening the experiment.

**Pre-run protocol:** [focused_bridge_2026-10-06/protocol.md](focused_bridge_2026-10-06/protocol.md).
The smallest setting is two independent Bernoulli concepts in one code dimension,
encoder energy one, probabilities 0.05/0.20/0.50 and importance vectors [1,1] and
[1,0.5]. The mathematics derives optimal decoder biases for fixed geometry and
reduces clean geometry selection to an angular objective. The experiment runs
36 fixed-step trainings (all six cases, seeds 0..5), checks a separately identified
361-angle landscape diagnostic, and computes exact Gaussian code-noise detection
risks. Both actual decoder and centered matched rules are reported separately.
The optimal-bias supplied antipodal and both mono retention codes are controls.

**Stopping rule:** finish these prespecified cases and independent student/teacher
reviews. Extend only when a correct mathematical prediction survives review and
the trained results support the geometry link. Numerical grids and convergence
diagnostics are not global-optimality proofs. Record failures and unfavorable
outcomes; do not automatically search optimizer settings, add loads or introduce
real models. At this point this entry records the protocol, not a result.

### 2026-10-06 — Focused bridge outcomes and independent reviews

The two student streams completed the fixed protocol. The available tools limited
the team to four total agent threads, so review roles were reused: the math stream
performed its student derivation and an independent agent checked it; the toy
student ran the experiment and root independently checked it. The scientific
settings were unchanged. No student signed off on its own work.

**Mathematics:** [student_derivation.md](focused_bridge_2026-10-06/math/student_derivation.md)
and [teacher_review.md](focused_bridge_2026-10-06/math/teacher_review.md).
Fixed-geometry global bias minimization is proved. Clean-trained equal-pair bias
is p(1+p)/(2(1-p+p^2)) for p<=.5; the actual threshold is .5 minus this bias.
For p=.5 and equal importance, all energy-one rank-one geometries are covered by
the proof: optimal squared column norms are (1+1/sqrt(2))/2 and
(1-1/sqrt(2))/2, with loss (9+2sqrt(2))/48=.2464255651. Both sign sectors attain
it; the equal pair and mono loss .25 are worse. For p=.5 and weights [1,.5],
retaining the important feature alone is globally optimal, with loss .125.
For p<.5 unequal importance, the equal antipodal pair is locally nonstationary.
Global low-p geometry and the full robustness boundary remain unproved.
Correctness has been independently reviewed; novelty has not been established.

**Toy run:** [results.md](focused_bridge_2026-10-06/toy/report_v1/results.md).
All 36 trainings completed in 68.06 seconds total, with all seeds retained.
Twenty-seven pass the loss-stability diagnostic and nine fail; no nonfinite
training failure occurred. Passing loss stability does not imply stationarity.
At low p with unequal importance, every projected-Adam outcome stays near an
equal pair despite substantial tangent gradients and lower grid losses.
Reoptimizing only the final biases closes at most 4.95e-7 loss, so this is chiefly
an encoder-optimization issue. Seed dependence remains at equal importance.
The two detector rules change the apparent noise tradeoff; clean reconstruction
improvement also need not improve binary feature detection.

Root's [independent toy review](focused_bridge_2026-10-06/review/toy_teacher_review.md)
verified 163 hashes, 96 evaluated models and 960 detector/noise rows. All 36
training trajectories reproduced exactly in this environment. Positive-noise
risks agreed with an independent scalar-noise calculation to 6.66e-16.
The review also confirmed strict-threshold rounding instability at p=.5,
weights [1,.5], final seeds 1 and 4: raw algebraic clean weighted detection error
.125 versus direct float64 ReLU error .25. These values are preserved and must
not be claimed as meaningful recovery of the nearly dropped feature.

**Justified bounded follow-up, protocol recorded before execution:**
[followup_protocol.md](focused_bridge_2026-10-06/followup_protocol.md).
This addresses the reviewed optimizer blocker with only two deterministic
one-angle solver diagnostics (p=.05/.20, weights [1,.5]), and attempts an active-
branch mathematical certificate for only the existing p=.20 unequal-importance
case. The model/objective/energy/noise values remain fixed. No broad solver search,
load sweep or pretrained model is authorized by this follow-up. At this entry's
creation, its follow-up outcomes are not yet known.

### 2026-10-06 — Bounded solver follow-up completed and independently checked

The prespecified two-case angle diagnostic is complete. Its
[report](focused_bridge_2026-10-06/toy/angle_diagnostic_results.md),
[raw run](focused_bridge_2026-10-06/toy/run_angle_diagnostic_v1/),
[independent teacher review](focused_bridge_2026-10-06/review/angle_teacher_review.md)
and [verification JSON](focused_bridge_2026-10-06/review/angle_verification.json)
are saved separately from the original projected-Adam run. No original seed,
failure, threshold discrepancy or source snapshot has been changed.

Both cases use importance [1,.5], encoder energy one, the same exact population
reconstruction objective and globally optimized biases at each angle. From the
single prescribed starting angle -pi/4, p=.05 reaches angle -.5745808452382377
after 1,279 accepted updates, loss .017742880541346515 and absolute angle gradient
9.978e-9. The p=.20 case reaches angle -.41625677289385893 after 678 updates,
loss .07775208251629454 and gradient 9.792e-9. Every accepted step is .1;
no halving, extra initialization or new solver configuration is used.
These results resolve the bounded optimizer blocker; a small gradient alone
does not establish global geometry optimality.

Independent checks verified all 21 archived hashes, all 1,959 saved iterates
and all 60 model/detector/noise rows. The reviewer independently enumerated
all sixteen activation subsets for scalar bias minima, evaluated the direct
angle derivative, checked Armijo decrease and energy, and integrated scalar
Gaussian detection probabilities. Maximum discrepancies were 6.94e-18 for
bias minima, 4.17e-17 for angle gradients and 2.78e-16 for detection probabilities.
No numerical correction to the scientific run was needed.

**Unfavorable and mixed results:** lower clean reconstruction loss does not
automatically improve concept detection. At p=.20, the improved mixed code
has lower clean weighted MSE (.07775208) than the mono control (.08), but the
actual trained decoder ties its clean weighted detection error (.10) and is
worse at every positive tested noise level. At sigma .30, the errors are
.159442 versus mono .147790. At p=.05, the code is worse at low noise, but
better at sigma .30 (.058316 versus .072790) and .60 (.223667 versus .227328).
These are only the prescribed noise points, not a proved continuous boundary.
All unrounded values, both mono controls, per-feature errors and the separate
midpoint detector remain in the CSVs. Reconstruction and detection are distinct
tasks, and favorable midpoint results cannot replace the actual decoder.

**Reproduction-only edit:** the working angle runner gained a --output option
after the run so a teammate can use a fresh directory. Its default and refusal
to overwrite existing directories remain unchanged. The original archived
runner and raw hashes were preserved. The --help interface was checked; no
scientific rerun was performed for this CLI edit.

The integrated [focused experiment README](focused_bridge_2026-10-06/README.md)
explains the motivation, formulas, settings, results, evidence and reproduction
commands. The mathematical certificate has its own independent review and
status; it must not be inferred from this numerical solver outcome alone.

### 2026-10-06 — One-case global geometry certificate passed independent review

The bounded mathematical follow-up is complete:
[certificate and derivation](focused_bridge_2026-10-06/math/low_p_certificate.md),
[independent teacher review](focused_bridge_2026-10-06/math/teacher_low_p_review.md),
[independent checks](focused_bridge_2026-10-06/math/teacher_low_p_check_results.json).
This strengthens only the existing p=1/5, importance [1,1/2], two-feature /
one-dimension, energy-one, free-bias tied-ReLU case. It does not retroactively
turn the earlier numerical grid or local solver into a proof.

Up to global sign, the globally selected encoder is
W=(1,t)/sqrt(1+t^2), where the attaining root satisfies
20t^3+175t^2-60t-59=0 and
-.442090239023400245 < t < -.442090239023400243.
The decoder biases are t(5t-1)/(21(1+t^2)) and 1/(5(1+t^2)).
The optimum objective is
(905t^4-320t^3+410t^2+441)/(5250(1+t^2)^2),
with value .077752082516294294514, strictly below either mono retention
control (.08 and .16). The angle diagnostic agrees numerically with this
separately established global population optimum.

The certificate covers all sign/retention sectors, feasible bias vertices,
ReLU kinks, geometry-region endpoints and the omitted infinity mono point.
It compares 256 finite joint bias branches using exact rational root isolation
and objective bounds. The student candidate ledger has 265 distinct feasible
points; the winning upper bound is strictly below every competing lower bound.
No numerical grid is used to establish global optimality.

The independent teacher reproduced the certificate in a fresh directory and
reviewed its completeness and exact-sign arithmetic. A separate construction
enumerated all 225 joint nonempty active-state subsets, obtaining the same
algebraic optimum from 30 distinct feasible candidates. This construction
shares the reviewed SymPy root-isolation/interval backend; it is not represented
as an independent computer-algebra implementation. The original student result
JSON and candidate ledger remained unchanged. No material mathematical repair
was required. The first execution's output-serialization failure and successful
repair remain disclosed in the certificate report.

**Exact detection consequence:** the important concept is correctly detected
in all four clean states, while the weaker concept's maximum clean decoder
reconstruction is strictly below .5. Thus its nonzero stored direction does
not imply detection under the actual decoder rule. The clean weighted detection
error is exactly .10, equal to mono, despite the strictly better reconstruction
objective. The unfavorable positive-noise results in the numerical follow-up
remain observations at the five prescribed noise points; no theorem about every
positive sigma or a continuous crossing is claimed.

**Current status and stopping:** the two-feature training-to-geometry link now
has independently reviewed exact examples and checked noisy-risk calculations.
The general sparsity/load/importance boundary is not complete, publication
novelty is not established, and no real-model transfer or recursive-training
result has been obtained. The next bounded mathematical question is to extend
the certified active branch over a stated range of frequency and importance,
compare competing branches, and derive the specified noise-risk tradeoff.
Do not begin a new optimizer search, load sweep or pretrained-model run merely
because the current tests are complete. Preserve the intended mathematics ->
controlled toy -> real-model research structure and the time constraint.

### 2026-10-06 — Frequency extension authorized and protocol recorded

After the teacher recommendation, the user asked to keep working. The next
bounded question holds importance [1,.5], load two concepts / one dimension,
encoder energy one and the existing objective fixed, and varies only activation
frequency p. The [Stage A protocol](frequency_boundary_2026-10-06/protocol.md)
was saved before the new analysis. It asks for the clean sharing-versus-retention
transition and its connection to the already specified noise risk.

The student derives a candidate local transition pc=(3-sqrt(5))/2; the global
branch comparison and independent teacher review are separate required steps.
The [finite verification protocol](frequency_boundary_2026-10-06/verification_protocol.md)
was saved after this prediction and before executing new numerical cases.
It fixes five p values (.05,.20,.35,.375,.40), existing noise settings and
exact population geometry comparison. No new training campaign is included.
Its execution is gated on the independent mathematical review. At this entry's
creation, the new numerical outcomes are not known.

The user also requested that plots be displayed directly in chat. The standing
workflow now requires inline plots, explanations and bullet-point reports of
what was done and found, including uncertainty and unfavorable outcomes.

### 2026-10-06 — Global clean frequency transition proved and reviewed

Stage A is complete: [derivation](frequency_boundary_2026-10-06/math/derivation.md)
and [independent review](frequency_boundary_2026-10-06/math/teacher_review.md).
For the fixed binary two-feature, one-dimension, energy-one tied-ReLU model
with free biases and importance [1,.5], the global clean transition is
pc=(3-sqrt(5))/2=.3819660112501051518.

For 0<p<pc, an opposite-sign mixed code strictly improves on the best mono
clean reconstruction loss, so every global minimizer stores both concepts.
For pc<=p<=.5, retaining only the important concept is uniquely optimal in
geometry up to global sign; the loss is p(1-p)/2. Equality belongs to the
mono regime. The proof covers both signs, both norm/importance orderings,
competing nonconvex weak-bias minima and zero-column endpoints. It does not
assert a unique explicit sharing geometry at every p below pc.

The student verified 15 symbolic identities and inequalities, and the teacher
independently checked 25 identities including active-subset loss construction.
No algebra repair was required by the review. An initial student checker failure
caused by substituting r^2=ac before expanding squared expressions is preserved;
expanding first fixed the checker without changing assumptions or formulas.
These checks support the algebra; the global theorem follows from the documented
branch-coverage and inequality proof, not a frequency scan.

The separately reviewed [noise endpoint derivation](frequency_boundary_2026-10-06/noise_limits.md)
shows that any fixed genuinely shared code has weighted detection error tending
to .75 at infinite Gaussian code noise, while mono tends to .5+p/2. Their
difference tends to .25-p/2>0 for p<.5. A finite-noise advantage therefore need
not be permanent; multiple crossings are possible. This does not establish a
negative difference at any specific p or count all roots.

The clean storage transition is not automatically the noisy robustness boundary.
The independent review passed before the fixed Stage B numerical execution was
dispatched. At this entry's creation, those new numerical results are not known.

### 2026-10-06 — Finite frequency verification and independent review completed

The fixed [five-case report](frequency_boundary_2026-10-06/toy/results.md)
and [raw archive](frequency_boundary_2026-10-06/toy/run_v1/) are complete.
No new training, frequency/angle sweep or optimizer configuration was introduced.
All four below-transition sharing optima have strictly separated rational value
intervals from every competing distinct candidate and both mono endpoints;
the p=.40 mono selection follows the independently reviewed theorem.

| p | Weak concept encoder energy | Selected clean weighted MSE | Mono MSE |
|---|---:|---:|---:|
| .05 | .295373681287 | .017742880541 | .023750000000 |
| .20 | .163490565429 | .077752082516 | .080000000000 |
| .35 | .002595127216 | .113740582191 | .113750000000 |
| .375 | .000121567823 | .117187402718 | .117187500000 |
| .40 | 0 | .120000000000 | .120000000000 |

These certify selected geometry at five stated points; the continuous clean
transition comes from the separate proof. The advantages near pc are small
(9.42e-6 and 9.73e-8 in MSE) and must not be portrayed as large practical gains.

The same actual-decoder Gaussian-noise rule gives mixed outcomes. At p=.20,
sharing remains worse at every positive primary noise setting despite better
reconstruction. At p=.05, it is worse at low noise and better at .30/.60.
The .35 and .375 cases show small intermediate-noise advantages. At .40,
selected geometry is mono, so all comparisons are identically zero. Both
detectors, both mono controls and all per-feature errors/MSE remain in the CSVs.

The predefined display formula evaluations and Brent brackets identify numerical
crossings at (.2079551941,.6252753374) for p=.05,
(.2698862926,1.0932765901) for p=.35, and
(.1277396994,3.3971473354) for p=.375. No crossing was found for .20 in the
display interval. This does not establish a complete root count or exact signs
at very small positive noise, where Gaussian probabilities can saturate.
The result supports a nonmonotone comparison, rather than assuming one permanent
robust phase after a single crossing.

Root's [independent numerical review](frequency_boundary_2026-10-06/review/teacher_review.md)
passed. It verified all 48 raw hashes, 150 primary risk rows, 1,200 plotted values
and six crossing brackets. An alternative 225-active-subset branch construction
per sharing case recovered the same exact optimum. Maximum detection and plotted
risk discrepancies are 5.56e-17 and 1.39e-16; crossing residuals are below 2.32e-14.
The shared reviewed rational-root backend and SciPy CDF library are disclosed.

**Independent-checker failure, preserved:** the first review failed an MSE
assertion because old unbounded quadrature missed central Gaussian mass at
very distant weak-feature ReLU cutoffs. For p=.375,sigma=.05 it returned zero
instead of the saved .2343468115. The failing source and six mismatches are
retained in the review folder. A diagnostic-script parenthesis typo was repaired
before that script calculated results. Replacing only the independent integrator
with a [-12,12] central-body integral and a Gaussian tail bound yielded agreement
to 1.39e-16, with omitted-tail bound below 3.90e-31. Acceptance thresholds and
experimental outputs were unchanged. The full independent review then passed.

Both original plots were visually inspected. The original exactly-zero .40 panel
has an unhelpful automatic 1e-17 axis scale. A separate [presentation plot](frequency_boundary_2026-10-06/report/actual_risk_difference.png)
labels equality, marks saved crossings and shades negative differences. No
numerical values or original archive files changed; plot provenance is recorded.
Plots are also displayed in chat, as requested.

The bounded one-case exact noise-sign calculation at p=.05,sigma=.30 uses only
an already evaluated setting. Its source and rational bounds are saved; its
independent review is separate. A student tool-usage interruption occurred after
those files were saved; root resumed the exposition and review rather than
discarding the records. At this entry's creation, that certificate's review
is still pending. It must not be inferred from the numerical root plot alone.

### 6 October 2026: exact noise-crossing certificate independently approved

The bounded [noise-sign proof](frequency_boundary_2026-10-06/math/noise_crossings.md)
and [teacher review](frequency_boundary_2026-10-06/math/teacher_noise_sign_review.md)
are now complete. This supersedes the pending review status in the preceding
historical entry. No new training, frequency or noise setting was introduced.

For the globally clean-selected p=1/20 code, the actual-decoder weighted
detection-risk difference from the clean-preferred mono control satisfies:

- Exact clean difference: Delta(0)=1/400>0, with all eight clean threshold gaps strict.
- At the already tested sigma=3/10, exact rational interval arithmetic gives a
  wholly negative enclosure, displayed approximately as
  [-.014474506712828471,-.014474506712749220].
- Exact infinite-noise difference: Delta(infinity)=9/40>0.

Continuity therefore proves **at least two distinct positive noise crossings**,
one in (0,.30) and one in (.30,infinity). This is an existence result for one
fixed selected geometry, not an exact root count, a certificate of the plotted
root locations, or a result for every frequency. It concerns average Gaussian
code-noise detection, not worst-case input attacks or AI safety.

The teacher reproduced the certificate into a fresh directory, independently
checked the geometry/bias mapping and interval/series calculations, and checked
all eight state probabilities at 100-digit precision. All checks passed; the
high-precision reference is a crosscheck and the rational enclosure supplies
the sign proof. Original results remain unchanged. This protocol is complete;
higher load and real-model transfer require their own focused protocol.

### 6 October 2026: verified frequency-milestone delivery

Created `output/Project1_Frequency_Transition_Code_and_Results_2026-10-06.zip`
with 317 files plus its internal delivery manifest (7,217,560 bytes). Before
packaging, all 48 current raw-run hashes and all 184 preceding focused-run
hashes matched their frozen manifests. ZIP integrity and every delivered file
hash passed. The independent-checker failure and corrected verification are
included, as are both mathematics reviews and the exact noise-sign certificate.

Archive SHA-256:
`b9de092c866757ed151f13d244890b2c33e996598c2c13c9bdd9429a0a542bcd`.
The `.sha256.json` sidecar contains every file hash. The earlier delivery ZIP
was not overwritten. The new archive includes a plan snapshot through the
approved crossing proof; this delivery confirmation was appended afterward.
The prior focused-bridge folder is included because the new verifier imports
its reviewed backend. Literature review text/index are included; literature
PDFs remain in the workspace. This packaging run adds no scientific case.

### 6 October 2026: derivation-document and teacher-review requirements

The user requires every new mathematical result to appear with full derivations
in the existing `Superposition_Recursive_Training_Derivations.pdf` and its
editable LaTeX source. Working Markdown proofs alone are insufficient. The
current integration therefore includes the clean-training/bias profiles,
dense-case optima, exact low-frequency selection certificate, global frequency
transition, actual-decoder noise formula, endpoint limits, two-crossing sign
certificate, and verification/tail-bound reasoning. Existing Project 2 content
is preserved; no new Project 2 mathematics or experiment is being introduced.

No further scientific experiment is authorized by this integration step.
The teacher is auditing both proof completeness and whether the results address
the intended Project 1 claim. The necessary remaining gap must be distinguished
from optional exact special cases, and population selection must remain distinct
from optimizer convergence. A project-readiness assessment and document review
will determine the next bounded action.

### 6 October 2026: full derivation volume updated and reviewed

Updated the existing
`output/pdf/Superposition_Recursive_Training_Derivations.pdf` in place.
The 62-page volume now integrates the complete new Project 1 mathematics
in Chapters 7--8: finite bias profiling, trained pair, importance derivative,
dense global optima, exact low-frequency geometry certificate, global clean
frequency transition, actual-decoder Gaussian risks, endpoint and noncommuting
limits, and the rational two-crossing existence proof. Full branch/feasibility
arguments and the computer-assisted certificate method are explained, not
replaced by equation lists or program success flags. Both saved plots are
included with their limits. Existing Project 2 content remains background.

The substantive teacher reviewed global coverage, all sign/norm/importance
orientations, competing weak bias minima, threshold equality, compactness,
certificate completeness, CDF/Taylor/Machin bounds, strict clean gaps, and
continuity. The requested explicit noncommuting-limit derivation was added.
Five further exact substitution checks confirmed the p=1/20 objective,
derivative, biases and branch feasibility. The teacher approved both chapters
and identified the remaining paper-critical scope/novelty/transfer decisions:

- [Document review](frequency_boundary_2026-10-06/math/teacher_document_review.md).
- [Project-readiness assessment](frequency_boundary_2026-10-06/math/teacher_project_readiness.md).

The updated volume preserves all 36 projected-Adam outcomes and their 27/9
loss-stability split, distinguishes stability from stationarity and population
certificates from practical learning, attributes M_i squared to existing
capacity theory, and distinguishes supplied midpoint-pair results from the
trained decoder's noise comparison. The historical eight-week schedule is
labeled as background, not a renewed budget or permission for broad grids.

Compilation passed with no overfull/reference warnings or page-boundary issues.
All-page contact sheets and full-size new mathematical pages/figures were
visually inspected. The portable single-source Overleaf project also compiled;
its normalized typeset text agrees with the updated PDF page by page. Source
ZIP integrity and every archived source-file hash passed. The pre-update PDF
and source are preserved in `tmp/pdfs/derivations_before_20261006/`.

Editable source: `research_notes/volume2.tex`; portable source:
`output/overleaf/research_derivations/main.tex`, with the `figures/` folder
included in `output/overleaf/Superposition_Recursive_Training_Derivations_Source.zip`.
Verification record:
`output/pdf/Superposition_Recursive_Training_Derivations.verification.json`.
PDF SHA-256:
`97c107a2b2d4d43f80245d6699a83dca29566bbdb18d1b1741886dfb1773c9aa`.

No new scientific experiment ran. The completed protocols remain stopped.
Do not accumulate extra toy root counts, precision levels or axes. The next
decision should resolve the exact established claim's novelty and one bounded
real-model transfer within Project 1; the full arbitrary-load/importance
robustness law is not established by this document update.

### 6 October 2026: same-outcome decoder-calibration control

After the retrospective evidence audit and prospective
`paper_decision_2026-10-06/calibration_protocol.md`, the senior reviewer approved
one bounded control at the existing globally solved dense case: p=.5, equal
importance, n=2,m=1, energy one, two relative-sign sharing optima and mono.
Geometry remained frozen; EVERY code received oracle population bias
calibration at sigma .30 and .60, with sigma zero as the clean anchor. No new
training, load/frequency campaign, detection metric or linear experimental arm
was added. Raw sources/settings/protocol/approval are frozen in that run.

The same reconstruction-MSE reversal survives calibration. Sharing MSE is
.3179305136707885 versus mono .31250541096332785 at sigma .30, and
.49113473370400085 versus .4670928069991759 at .60. Positive differences are
.00542510270746065 and .02404192670482495. The clean shared advantage remains
.24642556509887897 versus mono .25. Both relative signs agree to floating
precision. All ten nonzero-column calibrations passed the prescribed numerical
global gap <=1e-8 per feature, with 47--58 expansions; zero columns are exact.
No budget, exclusion or gradient-check failure occurred. Twenty derivative
checks differ by at most 9.1433e-11; all 85 archived hashes match.

This is a floating-point global-gap diagnostic, not an outward-rounded exact
certificate. Independent root Gaussian-quadrature/tail and ledger verification
is required before treating the comparison as a final research claim. Oracle
calibration is not a finite-data transfer result. Larger loads, novel explanatory
scope and real-model validity remain unresolved. The control stops at these
three supplied geometries and three stated noise settings.

Records: `paper_decision_2026-10-06/run_v1/`, `README.md`,
`calibration_results.md`, and the three-setting-only `calibration_control.png`.
The calibration-method TeX fragment is prepared separately for professor review
and integration into the existing derivation volume; that source is not modified
by this numerical step. The next action is independent review and the senior
claim/transfer decision, not another exploratory toy sweep.

### 6 October 2026: completed independent check and paper decision

The calibration control's independent review is complete. All 85 frozen raw
hashes matched. Direct bounded Gaussian integration checked all 36 saved
per-feature frozen/calibrated MSE values; maximum discrepancy was
1.943e-16, with maximum omitted-tail bound 3.913e-31. The checker imports
neither the experiment's Gaussian-moment routine nor its calibration solver.
Its report is paper_decision_2026-10-06/independent_review/results.json.
Curvature constants, interval bounds, excluded tails and active global lower
bounds also passed. No scientific run was repeated or altered.

The reportable result is: under equal latent width and encoder energy,
globally clean-optimal nonlinear sharing improves clean reconstruction, but
its noisy reconstruction disadvantage survives symmetric oracle population
bias calibration in the tied-ReLU decoder class. Sharing-minus-mono MSE is
-.003574434901 clean, +.005425102707 at sigma .30, and +.024041926705 at .60.
These are not adversarial guarantees or a full load-dependent phase diagram.
The qualitative clean/noisy tradeoff is established prior knowledge; exact
clean selection and this readout control strengthen our specific mechanism
claim but do not establish main-track publication novelty.

Senior decision: stop optional toy extensions. Specify ONE bounded real-model
mechanism test with a runnable fixed representation layer, justified feature
basis, matched width/energy, coverage-aware isolation comparator, same held-out
reconstruction outcome, one declared corruption and separate symmetric bias
calibration. No second model or changed metric is automatically authorized
to recover a preferred result. See professor_decision.md for the complete
GO/NO-GO criteria and one-day protocol planning ceiling.

The full Gaussian moments, scalar calibration derivatives, curvature and
infinite-tail bounds, numerical branch-and-bound procedure, sign symmetry,
linear reference derivation and result table are integrated into the existing
Superposition_Recursive_Training_Derivations.pdf, Section 8.11. The volume is
66 pages, compiled and visually checked, with no overfull or unresolved
reference warnings. Its final SHA-256 is
c80ceee2916d4d09599f4e0ecebf5f3f93a6b8c6dceabb5b6dfe38a980aa35dd.
Editable sources remain local. Plot-reproduction code uses only saved rows;
no additional noise evaluations were introduced.


## 6 October 2026 — this-week joint phase completion

The focused new mathematical candidate is a training-selected critical boundary: for epsilon = pc-p, weak storage is O(epsilon^2), clean sharing advantage is O(epsilon^3), and the noise ordering boundary is sigma ~ epsilon^(3/2). Symmetric oracle bias calibration changes the coefficient. An arbitrary-load fixed-geometry support bound is derived separately; it is not a universal monosemanticity theorem or a solution for arbitrary-load training selection.

Full derivations enter the existing companion PDF. Protocol, raw 70-digit results, novelty comparison and the exact bullet schedule are in joint_phase_theory_2026-10-06/. Four checks ran: constants approach predictions; the upper critical bracket failed at epsilon=.02, and the prescribed gate-scale brackets did not show the second crossing. No finite calibrated map or larger-toy result is claimed yet. Follow week_plan.md through 11 October; retain failures and stop additional toy families afterward.

## 6 October: completed validation and evidence-based stopping decision

- All six near-transition geometries now have exact global clean-selection certificates in the declared two-feature class. The frozen map contains 732 population-risk evaluations; five cases have two detected crossings, while epsilon=.02 has none on the prescribed grid (not an absence proof).
- All 12 symmetric-calibration endpoint comparisons resolved their signs. Independent verification checked 48 bias ledgers and 3,944 branch-and-bound nodes. The six boundary bisections stopped at ambiguous midpoints under the unchanged gap target; the last two scaled brackets contain the derived limiting coefficient 1.31874985. No unique-crossing or directed-rounding certificate is claimed.
- The broader 8-feature/4-dimension clean run retained every prescribed seed. Only one of five original dictionaries beat the monosemantic baseline; none passed the original stability check. Very loose Q/P scales made the proposed high-noise calibration uninformative.
- A specific optimizer stationarity diagnosis justified one predeclared repair: all five seeds, tangent-gradient descent, actual-loss Armijo acceptance, at most 2,000 accepted steps per seed and 120 seconds total. All five losses improved; three beat mono. None passed the joint-gradient threshold 1e-5. This does not establish converged or global training selection.
- Independent audits recomputed every original and repaired final loss and gradient, and checked all 10,000 saved Armijo decisions. Original outputs, repair outputs, failures and source hashes are preserved. A boolean CSV parsing error in the first repair checker is documented; the corrected independent audit is in independent_repair_review_v2.
- The proposed Q/P and nonbinary calibration arms are STOPPED because their bound scale is too loose and the selected dictionaries are not established stationary solutions. This supersedes those prospective numerical steps; it does not turn them into completed experiments. No second optimizer repair or another toy family is authorized by this plan.
- Completed paper material: the scoped two-feature clean-selection theorem, derived frozen/calibrated near-transition boundaries, finite population validation, and the general fixed-geometry support bound with its decoder-class limitation. Broader training-selected validation remains unresolved. Novelty is not established by successful verification alone.
- Next bounded step: specify one small vision transfer experiment with a matched-capacity mono/shared comparison, clean training selection, a fixed corruption model and frozen-versus-calibrated decoder policies. Do not launch diffusion, LLM or further optimizer searches in parallel. A real-model protocol must be fixed before training.

Evidence: joint_phase_theory_2026-10-06/{clean_global_certificate_reproduced,frozen_run_v1,calibrated_run_v1,calibrated_boundary_run_v1}; broader_toy_20261006/{clean_run_v1,repair_run_v1,independent_clean_review_v1,independent_repair_review_v2}. All mathematics and numerical limitations are included in the updated derivations PDF.


## 6 October — importance-family theorem, endpoint contrast, and fixed vision pilot

- The global clean-selection proof now covers importance eta in [0.48,0.52] and p in [0.35,0.42]. The training-selected local boundary retains exponent 3/2 with derived importance-dependent coefficients. This is a declared two-feature family, not arbitrary-load training selection.
- Four fixed importance cases passed exact clean root enclosures and frozen crossing bisections. All eight calibrated endpoint signs resolved at the prescribed gap. Independent review checked 32 calibration ledgers, 2684 nodes and 45 hashes.
- At eta=2/3 and p just below 1/2, the frozen leading noise coefficient vanishes while the calibrated coefficient remains positive. The full endpoint clean-selection proof and policy limits establish a qualitative decoder-policy contrast. Both predeclared finite tests showed sharing beating mono with frozen biases and mono beating sharing with calibrated biases. Independent audit checked all eight ledgers and 666 nodes. This is a reconstruction result under scalar Gaussian code noise, not adversarial or general AI safety.
- Full assumptions, proofs and finite results are integrated into the existing 92-page derivation PDF. Current PDF SHA256: 25b225cb7673f6c905f77bf43e69c97fa20d414ec0e81eae91d144807a57b442. This entry supersedes earlier page-count/hash status, preserving historical entries.
- Further optional toy families remain stopped. The fixed vision protocol has professor and independent implementation review. One official frozen ResNet18 checkpoint on 1024 seeded CIFAR10 training images, center-cell layer4 post-ReLU activations, first two eligible channels, 256/256/512 disjoint splits, task importance (1,2/3), train-RMS normalization and five fixed noise levels. Continuous-target implementation check passed; this is not real-vision evidence.
- Actual extraction has started under a 660-second outer limit. Dependencies, weights and dataset cache are outside the workspace. No channel replacement or noise expansion is allowed. Sharing must pass the clean-selection gate before noisy comparisons. Outcomes and unresolved calibration are to be appended unchanged after completion.
- Research novelty is distinct from proof/code verification. The new controlled results sharpen the hypothesis; neither a main-track venue nor learned semantic monosemanticity is established by these tests.


## 6 October — fixed real-vision pilot completed; no ordering reversal

- Genuine frozen ResNet18 extraction completed on1024 predetermined CIFAR10 images in229.203 seconds including acquisition. Channels0/1, zero fractions.48828125/.30859375, coactivation.37109375, training noise reference.8082696313648098. Independent raw-array/split/official-file-hash audit passed.
- Continuous clean selection passed the fixed gates: training sharing gain.01788302194236413, identical refined losses at256/512 angular resolutions, both refinements successful. Geometry selection remains numerical, not globally certified.
- All five fixed noise cases completed with resolved calibration gaps. Held-out sharing-minus-mono means are positive under both policies; every representation-risk95% paired interval includeszero. No held-out ordering reversal, robust phase boundary or semantic monosemanticity transfer is established.
- Positive-noise policy contrasts all have positive conditional paired-bootstrap intervals. Largest contrast.005946550683372661 with interval[.003553610227093272,.008243150734607126]. This is evidence of decoder-policy dependence for this operational channel pair, not a universal result.
- Independent audit checked35 evaluation artifacts,978 calibration nodes, all per-image losses and bootstrap summaries; max per-image discrepancy5.329070518200751e-15. Saved raw results remain immutable. No second pair/noise-grid/checkpoint search follows this pilot.
- Evidence: vision_transfer_20261006/{extraction_run_v1,vision_run_v1,independent_evaluation_audit_v1,plots_v1}; settings/reproduction/mixed-result account in its README.md. Continuous-target full derivation approved by professor and independent reviewer for integration into the existing PDF.


### Completed saved-record mechanism audit (no further experiment)

The professor checked all already saved noise cases, both output losses and both target0-zero/positive image groups. Their per-output sums match archived aggregate per-image losses exactly. Mono sits at the zero gate on271/512 zero-target images; sharing gate distances are displaced and heterogeneous. At the largest noise, zero-target images contribute.0040838581 (68.7%) to totalcontrast.0059465507; positive-target images contribute.0018626926. Calibration harms positive-target heldoutimages in both models (meanbenefits mono-.0044645, sharing-.0084218). This unfavorable finding is retained, not hidden. The grouping supports gate association, not causal isolation; no subgroup CIs/new significance tests or ordering reversal. Stop this pair/grid and the mechanism audit. Rawrecords/protocol/source/hashes: vision_transfer_20261006/mechanism_audit_v1 and mechanism_audit_summary.md.


### Final current document delivery

The existing Superposition_Recursive_Training_Derivations.pdf is now98 pages, including the full continuous-target profiling/calibration derivation, allfive vision comparisons and the saved-record gate audit. Independent proof/result/decomposition reviews passed. Compilation, all-page contact inspection, full-size newpage inspection, portable compilation/text equality and sourceZIP integrity passed; no overfull/reference warnings. Final PDF SHA256 a19fe80a6860907455f21473ceca10ea7917a688ced6b50831ba34607c75fbc7. EditableTeX remains local under research_notes/volume2.tex; allLaTeX and otherPDFs remain excluded from branch publication. This supersedes earlier PDFstatus/pagecounts while retaining them historically.


### Public no-LaTeX audit compatibility verified

The strict original manifest audit in the publicclone initially stopped because the uploaded snapshot deliberately lacks its TeX proof source. The live auditor now supports an explicit --allow-excluded-latex flag: reports each omitted proof hash as unverified, sets complete_original_manifest_verified=false, and still checks allavailable hashes and every numericalledger; missing nonTeXfiles still fail. Actual publicclone checks passed17/44 availablehashes and8/32 ledgers (666/2684 nodes) for endpoint/importance respectively. Original proof snapshots, manifests and scientific outputs were not modified. Public reports and checker source are in joint_phase_theory_2026-10-06/public_snapshot_audit_v1; initialpackagingfailure and limitations are documented in public_snapshot_audit_revision.md. This is no new experiment/mathresult.

## 6 October — paper assembly, exact-claim review and semantic resource gate

- The original question remains: for clean-trained representations, where does monosemantic retention beat sharing in corrupted reconstruction risk, as a function of frequency, importance, compression and noise? The current proved answer covers the specified two-feature/one-code-dimensional family. Decoder policy is a required coordinate of that phase comparison, not a replacement question. Arbitrary-load selection and recursive training remain outside current completed claims.
- `paper_assembly_20261006/manuscript.md` assembles the working abstract, model/comparator, global clean-selection theorem, exact critical coefficients, endpoint contrast, existing toy validation, mixed real-vision results, figure plan and limitations. Professor review found it faithful and requested three clarifications; numerical-bound qualification, calibration-split zero-noise baseline and explicit central coefficients have been added. This is a manuscript skeleton, not a submission-ready paper.
- `claim_novelty_review.md` directly rechecks eight archived primary fulltexts. Broad storage phases, biased gate suppression and mono/noisy tradeoffs are established. No exact matching conjunction of our global selector, selected critical risk law and calibrated/frozen endpoint was identified in those passages; this is a plausible narrow contribution, not a literature-absence proof or strict superset. Exact linked analytical-notebook overlap remains a specific audit gap pending its bounded follow-up.
- Before another real-feature risk test, `semantic_resource_gate.md` fixed one resource, provenance/semantic requirements and strict inspection budgets. The official Pach et al. NeurIPS2025 archive was checked at commit39dff5bd6dea67fc3ef350bc7b2312e5fcfc1493. Acquisition and corrected metadata inspection completed; no activations were fitted and no risk evaluated. Initial CSV parsing failed on macOS AppleDouble metadata; the cause and correction are retained.
- The candidate FAILED this follow-up's eligibility gate: released human preferences identify relative interpretability but no concepts, and opaque feature IDs lack the necessary per-feature model/layer/SAE mapping in the inspected release. The raw archive and paper are outside the workspace; metadata hashes and read-only provenance inspection are saved. This failure is resource eligibility, not a negative scientific risk outcome.
- `semantic_followup_protocol.md` fixes the conditional one-pair test, splits, same clean-selection gates, matched models, five noise levels, primary outcome, calibration budget and honest uncertainty/stopping rules. It is NOT ready to execute until a suitable externally documented feature artifact is obtained and actual IDs/provenance reviewed. No pair hunt, second resource search, new SAE training or optional toy extension follows this gate.
- No new mathematical result was derived in this assembly step. The reviewed 98-page companion PDF and editable source remain unchanged. New proof work, if needed for a concrete blocker, must still enter that volume. Current paper-critical work is eligible semantic evidence plus faithful submission assembly, not more optional toy cases.

Evidence and reproduction: `paper_assembly_20261006/` contains manuscript, professor reviews, claim-level comparison, resource protocol/decision, inspection script, raw metadata and parsing failure log. Keep every unfavorable result and missing prerequisite visible to teammates.

### Linked analytical-source comparison completed

The bounded novelty follow-up inspected the exact Wattenberg notebook, official Anthropic framework notebook and McGrath's primary article comment as source text, without executing downloaded code. Clean candidate risks, omitted-feature mean biases, risk-difference phase plots and continuous clean transitions are prior work; none is advertised as our discovery. No matching global energy-one Bernoulli selected Gaussian-code/calibration boundary was identified in these sources. McGrath's comment contains no external notebook link, so his undisclosed full derivation remains unavailable for equation-level comparison. This closes the available linked-source audit, not all possible literature overlap. `notebook_overlap_addendum.md` preserves exact cell references, URLs/hashes and assumption differences; the manuscript related-work section is updated accordingly.

## 6 October — bounded class-evidence transfer started

The missing hidden/SAE feature export is not being replaced by guessed concept labels. A professor-reviewed narrower operational test reuses the cached official ResNet18 class head: fixed official indices281(tabby) and207(golden retriever), rectified raw logits at the predeclared zero threshold. Official category mapping was verified before score inference. Class-supervised evidence coordinates provide independently named associations, not validated monosemantic hidden features, concept-presence ground truth or gauge-invariant classifier robustness. The stronger hidden-feature empirical gap remains.

Question: does clean scalar sharing of these named evidence coordinates keep its held-out reconstruction advantage under fixed Gaussian code noise, and does symmetric bias calibration change the comparison? Smallest test: one pair, genuine frozen head forward on4,608 seeded CIFAR images, splits256/256/4096, five existing noise multipliers and the existing reviewed continuous loss/calibration routines. Prospective protocol and teacher design review are `paper_assembly_20261006/head_transfer_protocol.md` and `head_transfer_design_review.md`.

Extraction started under1,200seconds with raw logits/source/provenance preservation. Before fitting/noise, independent adapter review and TRAIN-ONLY cat/dog association AUROC>.65 for both fixed scores are required, followed by original clean-sharing/zero/support/resolution gates. Gate failure stops the pair with no replacement IDs or thresholds. No new math or empirical win is claimed at this active-run checkpoint; actual outputs and failures will be appended after the fixed run.


## 6 October local / 7 October UTC — fixed class-evidence transfer completed and stopped

- The predeclared head test completed on 4,608 seeded CIFAR images in 304.453 seconds. Official class indices remained 281 (tabby) and 207 (golden retriever); raw logits, labels, indices and source hashes are saved. Training-only broad cat/dog AUROCs .9049522541 and .8081939799 passed the .65 gate. These are class-evidence associations, not ground-truth concept presence or hidden-feature monosemanticity. Zero rectification is checkpoint-logit-gauge dependent.
- Existing clean-selection gates passed. Sharing weights (.8354173789,.5496160505) have the same sign; training gain was .07107565834. The finite clean search is not a global certificate and this pair is not the opposite-sign Bernoulli critical branch.
- On the fixed 4,096 held-out images, sharing beat retention at every prescribed noise level under both decoder policies; all ten representation-difference intervals were below zero. Clean risks were .3337900489 and .4048455789. Primary calibrated sharing-minus-mono difference at multiplier .4 was -.07326887547 with conditional paired 95% interval [-.0916031457,-.0538851969]. Both absolute risks increased under noise; there was NO ordering reversal or transferred phase boundary.
- Calibration contrast was negative and resolved at .05/.10, unresolved at .20, positive and resolved at .40 (.00061731431, interval [.00034682029,.00089973715]). It never changed the winning representation. At .40 both models benefited from calibration. Ordinary encoder/tied-decoder energy is matched; importance-weighted noise sensitivity is not separately matched, and is part of the declared reconstruction mechanism.
- Independent saved-record audit passed: 9 extraction and 38 evaluation manifest files; all 896 calibration nodes; independent Gaussian losses, association checks, indices and all 2,000 paired bootstrap draws. Maximum risk discrepancy 4.44e-15. This audit did not repeat forward inference; intervals are conditional on fitted models and pointwise, not simultaneous or accounting for training uncertainty. Original outcomes are preserved unchanged in head_transfer_20261007/.
- Stop this pair and grid. No replacement classes, thresholds, extra noise or optional toy families. Paper-writable evidence is a resolved held-out sharing benefit plus policy dependence under the declared operational reconstruction test; the hidden-semantic feature gap and real phase-boundary claim remain unfulfilled. The next step is faithful submission assembly around the reviewed two-feature theorem, controlled phase checks and both real-pilot outcomes.
- Updated existing derivation volume: 101 pages, new Section 8.28 includes complete methods, outcomes, plots, audit and limitations. Compilation/layout checks, all-page contact inspection, full-size new-page inspection, portable compilation/page-text agreement and ZIP integrity passed. PDF SHA256: 48be78af936fd56642d64b00d2778bdfd0756d7541c4eb972d982abc38096fe8. Local editable source updated; no new theorem is asserted. Publication must remain nil-research only, with all LaTeX and all other PDFs excluded.


## 7 October — two independent reviewers: applicability obstruction, no new real-model success

- Two independent AI reviewers (mathematical and empirical roles, not human professors) cross-critiqued assumptions, constructive proof and experimental relevance. Full records are professor_bridge_review_20261007/. They rejected an immediate importance sweep before its storage-transition prerequisite was checked.
- The bounded saved-record diagnostic computed moments for the two existing real pairs and read only existing neighboring angular-grid losses. No new extraction, fitting, importance or noise sweep, resource search, or symbolic fitting occurred. The independent checker verified six splits and sixteen neighbors via a different moment formula and exact record lookup.
- In the specified nonnegative finite-L2, energy-one scalar tied-ReLU model, w(theta)=(sqrt(1-theta^2),theta), b=(0,E X2) has clean risk eta Var(X2)-2 eta Cov(X1,X2)theta+o(abs(theta)). Retained-coordinate error is O(theta^2), including zero gates. Nonzero covariance permits a strict nearby sharing improvement with matching sign; free-bias optimization cannot remove the feasible improvement. Both means positive excludes both exact mono orientations for every positive importance. This is a familiar covariance/regression mechanism, not a major novelty claim.
- Actual TRAIN covariance: hidden channels .09338142610709144, class scores .16331401299655118. The existing 512-grid positive-sharing secants at retain-first are -.12354237918/-.21706549132, compared with feasible-path derivatives -.12450856814/-.21775201733. Do not equate finite profiled secants with exact profiled derivatives. Positive covariance also appears in the other splits descriptively; no population inference was performed.
- Therefore NO-GO for an importance-driven exact mono-onset scan of these unchanged empirical pairs as validation of the independent-Bernoulli critical law. Numerical near-zero weights are not a genuine mono phase. This does not prove that corrupted-risk crossings are impossible, and does not complete the real-model research target.
- The reviewers also rejected two automatic rescues. A full correlated-Bernoulli phase extension needs new global/competing-branch work and does not itself bridge continuous features. An eventual calibrated high-noise crossing is ALREADY proved by our arbitrary-load fixed-support bound and is caused by noise exposure versus mono's uncorrupted omitted-coordinate constant; even full-support orthogonal geometry obeys that limit. Hunting for that crossing would not validate the critical law or semantic robustness. No new high-noise points were run.
- Complete applicability proof, elementary frozen high-noise L2 scaling, existing calibrated-limit interpretation, diagnostic and stopping decision are integrated in Section 8.29 of the existing derivation PDF and local editable TeX. Final PDF:104 pages; SHA256 caf0779cd3fed7c4f663820ef6c44c492336ebc6e07ebd167416e0d3cfd81b95. Proof review passed; compilation/reference/layout, all-page contact inspection, full-size new-page inspection, portable page-text agreement and ZIP integrity passed.
- Actual research status: scoped controlled critical theorem and matching toy checks remain supported; larger learned-toy extension failed stationarity; native real critical boundary/exponent and hidden monosemanticity remain unestablished. Another experiment needs a mathematically justified prediction for its actual distribution/comparator, not a manufactured reversal. This audit sharpens the failure diagnosis; it is not a new main-track success. Public branch remains nil-research; no LaTeX or other PDFs may be uploaded.

## 7 October — prospective GO for one controlled learned-image comparison

- Question: does the existing finite clean/noisy mono-sharing comparison remain predictable after a learned visual front end replaces ideal feature inputs? This is controlled visual validation, not native ResNet/diffusion transfer or a test of the critical 3/2 exponent. The native-model gap remains.
- Use the existing globally solved independent fair-bit fixture: p=.5, equal importance, energy-one scalar encoder and tied ReLU decoder, noise standard deviations 0 and .30 ONLY. Archived ideal clean difference is -.003574434901; calibrated noisy difference is +.005425102707. These motivate the fixture but will not substitute for predictions at actual fitted parameters.
- Fixed model/dataset: one CPU CNN, seed20261008, at most80 epochs/180 training seconds; 256/64/256 disjoint cached CIFAR backgrounds with all four disk/bar states per background and shared within-quartet nuisance. Soft float64 sigmoid scores must remain continuous. No hard threshold, temperature change, label substitution or postfailure repair.
- Fit the clean compressor on the first64 training-background quartets (256 observations, selected before training), encode learned scores r, reconstruct true planted X. Both mono orientations compete on training loss. Compare256/512 angular searches with exact empirical bias profiles; record the ideal-optimum coupling bound on optimization excess rather than claim finite-grid globality.
- Uniform fixed-target risk-root error is at most delta=||r-X||_L2 for equal importance and energy one. Require train/calibration/test recovery <=5e-4, compressor optimization-excess upper bound <=1.5e-3, resolved numerical fitting/calibration and realized-parameter ideal sign enclosures. Save actual weights, biases and negative-clean/positive-noisy predictions BEFORE held-out inference. Any failed gate stops this single experiment, retaining unfavorable outputs.
- Smallest test: one generator, one model, one seed, two noise points. Source and prospective mathematical/empirical reviews are in professor_bridge_review_20261007/. No new experiment result is asserted by this entry. Reviewers remain assigned through execution and independent outcome review; completed bounded design assignments do not mean the project is done.

## 2026-10-08: bounded native CL/NCL classifier test submitted

- Question: does CL's clean classification advantage over a more class-consistent NCL backbone reverse under Gaussian input corruption, and can validation-only decision margins predict the crossing? This addresses the native-classifier gap left by two-feature compressors on real activations. It does not validate the toy critical exponent or isolate monosemanticity causally.
- Frozen settings and stopping criteria: `real_network_ncl_20261008/PROTOCOL.md`. One official CIFAR-100 checkpoint pair; identical clean linear probes; seeded 45000/5000 FIT/VALIDATION split; TEST untouched until clean and prediction gates pass. No checkpoint, feature-head, pair or corruption-grid hunting after failure.
- Cluster scratch: `/scratch/idas3/ncl_native_20261008_v1`. Checkpoints are hash-verified. CIFAR-100 downloads directly to scratch. Slurm clean job 11211651 and dependent conditional job 11211781 are submitted. Last observation: both queued; no images scored and no scientific outcome available. Resource request was shortened to one hour and broadened to any GPU while pending; scientific settings are unchanged.
- The classification margin/Jacobian derivation and approximation-error bound are integrated into Section 8.34 of the existing PDF and editable source. They are conditional standard calculations, not novel experimental evidence. PDF compilation and visual checks passed.
- Automatic thread follow-up `finish-bounded-ncl-cluster-test` checks every ten minutes, repairs only specific infrastructure blockers, retrieves and verifies saved outputs, reports failures, and stops at a scientific gate or completed bounded run. It expires by 13:00 UTC on 8 October 2026. Further details and append-only execution record: `real_network_ncl_20261008/RUN_STATUS.md`.

### Native test execution update and pre-outcome amendment, 8 October 2026

- GPU scheduling blocked the initial clean submission. Pending job 11211651 was cancelled. CPU replacement 11212068 started downloading a redundant archive but produced only provenance, no features/probes/results. That download-only attempt was preserved and replaced with CPU job **11212169**, running on Physics allocation and waiting for the already-running MD5-verified prefetch. Conditional job **11211781** now depends on 11212169. Detailed immutable chronology is in real_network_ncl_20261008/RUN_STATUS.md.
- At **06:47:51 UTC**, before any scientific image scoring and before clean_run_v1 existed, the protocol was amended to separate two questions: whether the native corruption ordering reverses, and whether the affine margin approximation predicts it. Clean prerequisites still must pass. If prediction gates fail, the predictive claim is rejected, but the already-fixed native TEST curve is evaluated to answer the central phenomenon question. There are no changes to models, probes, splits, noise grid, sample sizes or success thresholds, and no postfailure hunting.
- Original protocol/code are preserved on scratch, original protocol is also saved locally, and PRE_OUTCOME_AMENDMENT.json records timestamp and original hashes. The clean script is unchanged. No scientific outcomes were available when this decision was made. This is a design correction, not a positive research result.

## Source-justified projected-representation follow-up, 8 October 2026

- The backbone experiment failed both prerequisites and remains failed. Independent error/split/interval checks and cached-feature consistency checks reproduce its results. Section 8.35 and the saved plot now document that failure; no corrupted TEST images were evaluated for it.
- A concrete experimental-choice error was identified in the anchor's actual released source (commit d8519e994d8e0ccc98ad6d55978c58d70c72421e): its linear classifier consumes the projector output, with ReLU for NCL. The predecessor's default bare-backbone probing path did not reproduce that representation choice.
- The smallest source-justified resolution is one separate projected-feature comparison, registered before projected features were computed. It retains the same checkpoints, splits, fixed probe procedure, noise grid and stopping rules. It is an adaptive follow-up after a failed backbone experiment, not a retrospective success of the original protocol. No further head/layer/checkpoint search follows failure here.
- Native projected clean prerequisites pass: CL error 0.443000 versus NCL 0.464800; paired difference +0.021800, interval [0.011000,0.033400]. Class consistency 0.010001187 versus 0.114704363; difference +0.104703176, interval [0.101658631,0.108490251]. This establishes the starting contrast only.
- The validation affine predictor failed: at sigma=.04, error discrepancies are 0.060500 (CL) and 0.0754375 (NCL), and relative centered-logit RMS residuals are 1.142834 and 1.105300. It predicts no crossing and cannot support a predictive claim. The failed prediction was frozen and hashed before the independently specified native TEST curve began. That run is in progress; no reversal conclusion is available yet.
- Files: real_projected_ncl_20261008. Scratch: /scratch/idas3/ncl_projected_20261008_v1. Clean CPU job 11212390 completed; conditional CPU job 11212391 is running on Physics. These are computationally actual native networks with their original projector; no toy compressor or synthetic feature replacement.


## Completed native outcome and independent checks, 8 October 2026

- Both jobs completed. The native corruption computation took 12 minutes 45 seconds on Physics CPU resources. The SSH connection remains open; no original user job was changed.
- The affine prediction failed and was frozen before TEST scoring. It predicts no crossing. Its frozen hash is c643b6e46cd7f170937cd95b0bac89d7c303463a3392e3c20d3c0443664eec00. This failure is not repaired by the subsequent observation.
- On the official 10,000-image TEST set, CL wins clean: NCL-minus-CL error +0.016500, simultaneous conditional interval [0.0048246875,0.027600]. At sigma .12, NCL wins: difference -0.0122333333, interval [-0.018684375,-0.00607489583]. At sigma .20 it also wins: -0.006500, interval [-0.0108502083,-0.00211645833]. This establishes the native ordering reversal at evaluated noise levels for this checkpoint/probe pair.
- The .08 difference is unresolved. The first point-estimate crossing lies between .04 and .08; linear interpolation .078352941176 is descriptive, not a successful forecast or a crossing confidence interval. At .30 CL regains a small advantage; both accuracies are below 3%, near 1% chance. There is no evidence for a unique permanent phase transition.
- Independent NumPy checks reproduce saved errors, paired-image simultaneous bands, decisions, prediction curve and hash. Cached-feature class consistency was separately recomputed. Complete scientific arrays and logs are in outputs; large training caches and checkpoints remain on scratch.
- The earlier reconstruction theorem has a different loss, noise location and representation. Its numerical boundary and critical exponent are not validated here. Existing monosemanticity papers already show robustness gains: this one comparison is not publication novelty by itself, a causal monosemanticity intervention, or a completed ICML contribution.
- Sections 8.35 and 8.36 retain the failed backbone prerequisites, successful native ordering reversal and failed prediction. Current derivation PDF and editable source compiled successfully; new pages 96--99 were visually checked without overflow.
- The remaining paper-critical gap is a finite-noise explanatory/predictive mechanism, with independent replication. One post-outcome, validation-only gate diagnostic is registered separately: at the already failed sigma .04, compare full affine logits with affine backbone plus exact nonlinear projector. If the latter fails existing thresholds, stop projection-only repairs. No new TEST evidence or retrospective prediction success is claimed.


## Bounded gate diagnostic completed

- Physics CPU job 11212585 completed. This is explicitly post-outcome validation analysis, not a revised successful prediction.
- At sigma .04, affine CNN plus exact nonlinear projector fails both networks: error discrepancies .0599375/.0830000 and relative centered-logit RMS residuals 1.145880/.960406 for CL/NCL. Stop projection-only repairs.
- All actual/approximate logits are saved, unlike the first prediction run's aggregate residual record. Independent NumPy recomputation reproduces errors and residuals. No TEST images were loaded.
- The exact saved-record energy decomposition attributes .716019/.678497 of full-affine residual energy to the empirical direction mean for CL/NCL. This mean includes sampling variation. It is descriptive evidence of a substantial coherent component, not causal attribution or a crossing law.
- Full assumptions, derivation of the standard residual identity, outcomes and plot are integrated in Section 8.37 of the existing derivation volume and editable source. No new novelty claim is made.


## Two additional probe seeds completed and stopped

- Physics CPU job 11212673 completed. Fixed seeds 20261018/20261019 both reproduce resolved CL-clean/NCL-corrupted ordering on the same native networks. Clean differences +.0162/+.0151; sigma .12 differences -.0119333333/-.0115666667, with all four simultaneous conditional intervals excluding zero.
- Independent saved-record verification reproduces validation argmax/errors, TEST differences, all 2,000 bootstrap draws, intervals and decision. Protocol, weights, histories and raw outcomes are retained in outputs/probe_replication_v1.
- This is a post-outcome reliability check on reused TEST images and fixed backbone checkpoints, not a blinded boundary prediction or backbone-seed replication. Stop at two additional probes; do not search more seeds/noise points.
- Methods, outcomes, limits and plot are integrated in Section 8.38 of the derivations volume and its local editable source.


## Saved native decision accounting

- No new forwards or fitting. Exact clean-to-noisy error accounting reproduces the saved curve at every fixed level.
- At .12, clean deficit +1.6500 points, new-error difference -2.2667 and recovery contribution -0.6067 sum to -1.2233. Different clean populations make the unconditional loss difference insufficient by itself for conditional robustness.
- Among the same 4,502 images both classifiers get right clean, CL has lower sampled error at .04, but NCL has lower sampled error at .12. Their unconditional contributions are +1.6433 and -.7867 points. This is descriptive evidence that the native reversal also occurs within a common initially correct population, not a geometry attribution or boundary prediction.
- The standard exact identity and its derivation, numbers, limits and plot are integrated in Section 8.39. Stop this accounting at the saved fixed grid; no new subgroup search or significance claim.


## Matched-rank prevalence control and class-bias prerequisite

- Physics CPU job 11212722 completed. At one declared 7% selection budget, CL/NCL purity is .06608259/.08959360. Difference .02351101, conditional interval [.02009444,.02587170]. Independent selection/count/bootstrap verification passes.
- NCL has 127 zero cutoffs among 232 nondead coordinates. This is equal rank-selection count, not equal positive firing rates. It is a sensitivity control on a class proxy, not ground-truth monosemanticity or causal attribution. Stop at one budget.
- Saved-record common-drift check finds 12.095%/3.983% of affine residual energy in a common class-only shift for CL/NCL, below the declared 25% criterion. No global-bias calibration experiment is run. This does not prove calibration irrelevant.
- Outcomes and measurement definition are integrated in Section 8.40; the class-bias stopping decision is in Section 8.37. No new novelty claim or successful native boundary prediction.


## Single finite-response screen rejected

- No new forwards. Replacing the zero-noise derivative with the saved actual logit change at sigma .04, scaled linearly on the existing grid, predicts no ordering reversal. This post-outcome candidate fails its declared qualitative screen; no anchor or exponent search follows.
- Individual responses at the anchor agree by construction, not as evidence of a predictive law. Population prediction still uses the registered clean-baseline/increment construction.
- The approximation, its affine-ray assumption, failed points and stopping decision are added to Section 8.37. Original frozen prediction and native outcomes remain unchanged.


## 2026-10-08: fixed same-network semantic-sharing comparison

The registered clean-to-corrupted reversal criterion fails. This run does not establish the requested mono-versus-sharing boundary.

The exact restricted toy boundary remains as derived in the volume. Real operational subset results, including failures, are in real_projected_ncl_20261008/outputs/within_network_v1/. Class purity is a proxy, not semantic ground truth. This completed protocol does not justify an additional setting search.


## 2026-10-08: return to the lecture detection boundary, n=4/m=2

Ran the fixed five-frequency/three-seed learned geometry test, preserving the lecture detection risk, energy control, code noise and omitted-concept costs. At p=.20 seeds 0/1 approach antipodal pair blocks and cross at .279937/.279916, versus analytic pair .279939; seed2 has no clean advantage and is loss-unstable. Seven of 15 pass loss stability, eight fail; all retained. Three fresh simulation checks pass. Independent state-loop risks agree to 1.56e-15. This validates a learned four-concept occurrence of the pair mechanism, not an arbitrary-load law or new native-model result. PDF section8.42 and learned_four_concepts_20261008 retain every result. Stop this run without retries.


## 2026-10-08: five concepts/two dimensions, registered load check

Same lecture detection risk and energy2; 15 trainings, all retained. Only p=.10 seeds pass loss stability and these sacrifice one concept; near-zero roots range from 3.15e-7 to 6.72e-5, associated with tiny columns. p=.20 has numerical finite crossings in two unstable final encoders, not a reliable learned boundary. Independent full risk and simulation verification completed. No real-model or publication novelty claim. Stop the registered test; the blocker is reliable geometry selection, not risk computation. Full setup and derivations added to Section8.43.


## 2026-10-08: direct fixed-geometry boundary and detection repair

Checked original plotting code: colours and contour were both analytic, not an experiment. Direct n5/m2 energy2 regular-pentagon extension uses the same midpoint risk: p=.2 clean .40352 versus mono .6, numerical root .17108537. Independent simulated heatmap colours agree with exact contour. Separately repair the three saved p=.2 encoders by training detection at fixed noise .02 and fitting/fixing score thresholds and constant-output options. All pass the registered projected-gradient check, with roots .202698/.185423/.184090 and clean risks .28/.32/.32 versus .6. Local small-noise plateaus are not global optima. Two seeds use a constant output. Heatmaps sweep evaluation frequency only, not retraining. All 14400 formula values independently verified. No novelty/native-transfer claim. Full assumptions and derivations in section8.44; bounded tests complete.


## 2026-10-08: controlled visual bottleneck detection boundary

Exact toy formula already exists. New bounded CNN pair learns the imposed n5/m2 mono/pentagon code directly from semi-synthetic images, keeping fixed midpoint heads and Gaussian bottleneck noise. All new data/cache/tmp on D:. Train/cal/test backgrounds64/32/128, official test split held out;80epochs, same initialisation, no retry. Ideal prediction .17108537; calibration-only .16849808, hashes frozen before test. Held-out clean errors sharing .39495/mono .6; reversal bin .15-.175, both predictions inside; registered transfer criterion passes. Independent output/hash/split checks pass. Bootstrap whole backgrounds gives clean gap interval[-.207669,-.201681]; all root midpoints same bin, not zero uncertainty. This is controlled learned visual encoding of imposed codes, not natural monosemanticity, pixel-noise or diffusion transfer. No novelty claim. Full assumptions/derivation/results in Section8.45 and saved run folder. Bounded test complete.


## 2026-10-08: fixed visual training-seed replication and focused novelty check

Original plus three pre-specified additional seeds all pass; all observed p=.2 crossings [.150,.175], ideal .17108537, calibration .16753-.17057. Independent raw replay exact and Gaussian grid difference <=2.22e-16. Same data/noise, imposed geometry, bottleneck corruption; no natural concept/pixel transfer claim. Controlled study complete. Novelty check confirms qualitative reversal/phase changes and Gaussian matched-filter decoding precedents; precise budget-matched comparison plus prospective controlled visual validation is the candidate contribution, not a certified first or established main-track result. Stop extra seed runs; assemble existing scientific claims before expanding. See visual_seed_replication_20261008/README.md and NOVELTY.md.


## 2026-10-08: separate n5/m5,m6 wide-regime comparison

See wide_regime_n5_m5_m6_20261008. All-concept mono energy2 vs full-rank overlapping energy2 code. Clean p=.2 risk0 vs.2448; fixed midpoint reversal is mono-to-overlap at sigma.385736, explained by a high-noise prior/threshold effect, not superior optimal robustness. Three prescribed-geometry CNN pairs replicate reversal in [.375,.400],[.375,.400],[.350,.375]; calibration curves pass pre-registered .03 error criterion. Ideal root outside third bin, not exact agreement. Independent replay/formulas pass. m6 is unused-coordinate padding only, exact invariance verified. Pentagon zero-noise tie erratum .4496 under strict rule, raw .40352/.39328 not exact math values; positive-noise contours unchanged. Math and full code integrated into both PDFs/TeX. Stop fixed comparison; no spontaneous geometry/novelty claim.


## 2026-10-09: learned-frequency n5/m2 batch

18 fixed starts over six training frequencies, calibrated frozen detectors, energy2. 15/18 have finite-noise reversals; p=.5 has none on tested range. Independent positive-noise risk/replay checks pass. Original zero-noise replay fails at threshold ties (max 0.03330); diagnostic clean-gap envelopes retain advantage for 18/18. Only 7/18 final post-calibration gradients meet1e-5. Constant-option plateaus and subsequent calibration prevent claiming joint optimization across starts. Strong training-selection objective not met; no extra experiments appended. High-noise fixed-detector limit explains why reversal existence alone is insufficient; full derivation added to volume2. See learned_frequency_boundary_20261009/README.md and TEACHER_REVIEW.md.


### 2026-10-09 recovery: joint convergence repaired

Same18 initializations and six frequencies, training-only calibration/joint optimization alternation, no extra settings. All18 pass final joint local-gradient and calibration-gain criteria. Fifteen reversals persist; threep=.5 runs have none on the tested interval. Independent positive-noise replay passes, zero-noise ties remain sensitive and preserved; all18 unfavorable-tie clean-gap envelopes remain negative. Boundary depends on the final local code, not a universal optimizer prediction. Full records learned_frequency_boundary_20261009/RECOVERY_RESULTS.md; derivation source section8.51.4. No CNN run; stop this recovered bounded batch.


## 2026-10-09: three learned-code crossings through CNN encoding

Four fixed CNNs completed; same architecture/initialization, fresh64/32/128background split excluding original IDs. Predicted roots .258800,.113987,.128912; observed [.255,.260],[.105,.110],[.120,.125]. All ideal errors<=.00649 within registered.025. Predicted order survives; paired bootstrap separates allthree, conditional on one initialization. Two ideal roots outside fine test brackets: transfer approximate. Independent Gaussian/replay/hash/split/bootstrap checks pass. Code targets prescribed, code noise only; no spontaneous visual geometry/pixel result. Saved visual_learned_boundaries_20261009/README.md; derivation section8.52 and manuscript updated. Bounded experiment complete; no extra runs.


## 2026-10-09: task-label-trained visual boundary

Two CNNs completed the registered protocol with no target code coordinates. Clean risks .333890 shared and .600000 mono. Frozen calibration root .321641839 vs held-out bracket [.315,.320], error .004141839; max curve error .009425782. Both registered criteria pass. Training-only affine approximation root .309517094 passes crossing tolerance but full-curve error .150566720 FAILS .03 criterion. Calibration affine residual fractions .0347655/.0144214. All512 bootstrap roots resolved; conditional interval [.3125,.3225]. Independent hashes/timing/split checks, saved-weight code replay, all raw losses and bootstrap replay pass; actual-norm Gaussian discrepancy2.311e-9 is recorded. Budget now centered training signal energy2, NOT dictionary energy; mono readout restriction is not a causal semantic certificate. One initialization, synthetic marks, code noise. Full assumptions/reused derivation and failed gate integrated into volume2 Section8.53. Stop this bounded test; no rescue runs. Files: project1_toy/task_learned_visual_20261009/.


## 2026-10-09: frequency interpretation correction

Explicitly separated p_train (learned model distribution) and p_eval (frozen-model scoring). Existing CNN heatmaps are frequency-shift diagrams, not retraining across p. Fixed dictionaries have no p_train. Toy recovery already trained .10,.20,.35,.50,.65,.80 with3starts each. Allfive-feature empirical diagrams use homogeneous independent p; heterogeneous p_i is a derived weighting generalization, not a completed experiment. Relabelled figures preserve original values; all archived run files stay unchanged. Updated main research notes, derivations and focused manuscript. The next necessary CNN test should vary p_train and use p_eval=p_train, before pursuing heterogeneous frequencies or new architectures.


## 2026-10-09: matched training frequencies completed

Question: does the task-trained visual boundary change when training frequency changes, rather than only reweighting a fixed encoder at test time? Protocol was written before four new networks were trained. Five independent concepts have the SAME probability within each condition. n=5,m=2. Three conditions .10/.20/.40, matched p_eval=p_train; .20 weights reused. One initialization, identical development sets, fresh common test backgrounds.

Calibration crossing predictions pass at all three conditions. Predicted roots .469476/.321642/.228357 versus observed brackets [.450,.475]/[.320,.325]/[.225,.230]. Full calibration curves also pass .03 tolerance. Training-only additive approximation FAILS its full-curve criterion at .20 (error .153333); .10/.40 pass. Conditional bootstrap intervals and all outcomes are in run_v1/results.json. The ordering is a numerical observation, not a universal law. Comparator structure partly guarantees a high-noise reversal. This is synthetic marks and bottleneck noise, not ordinary image-corruption robustness or an isolated causal monosemanticity effect. Unequal p_i NOT run.
Independent verification completed. Notes and derivation source updated. Stop this bounded run.


## 2026-10-14: bounded mentor-meeting evidence

# Verified pre-meeting results — 14 October 2026

## Boundary plan

1. Corrected the budget comparison. For p=.20, equal fitted dictionary energy2 yields ideal pentagon crossing .171085 vs CNN observed [.130,.135]; RMS-readout amplitude1 yields .426533 vs [.215,.220]. The unrescaled .32 vs .171 comparison was not budget matched. These new normalizations use a training-fitted approximate dictionary and are not exact per-column amplitude matching.
2. Measured training-only concept geometry at .10/.20/.40. Shared test residual fractions .004468/.034207/.005942; concept strengths differ. CNN learns geometry, not an exact prescribed pentagon. No additional representation training for this analysis.
3. Added two CNN initialization pairs at p=.20, keeping the first pair as an explicitly reused reference. Allthree calibration predictions pass: .321642 vs [.320,.325], .300217 vs [.300,.305], .309281 vs [.305,.310]. Allthree full-curve tolerances pass. Training uses the existing weighted BCE surrogate, not exact Gaussian detection loss. Same data, no new dataset replication.
4. Pixel noise tested separately, clipped Gaussian on[0,1] images, four draws at each fixed severity. Only1/3seeds crosses, between .30and.40;2/3still favor sharing at .40. No common pixel-noise boundary or theory prediction established. No severity extension or seed replacement.

## Dispute plan

5. Known-data scale pilot, five orthogonal concepts with unequal rates, fixed latent data/dictionary, published tied L1 SAE implementation,20atoms,3seeds. Baseline reconstruction/count gate passes. Latent usage count3.413856, not the literal5concepts. Mean SAE effective count grows from3.4372 at scale1 to4.2555 at scale4 (+23.81%), while geometry/latent usage are fixed. A measurement sensitivity result, not yet an explanation of adversarial training.
6. Objective homogeneity verifies, but scaled-input vs matching-penalty trained counts miss5% correspondence for2/3seeds at scale4. All results retained. TopK prototype reconstruction is not exactly scale-invariant in finite training; not a reproduction of Gorton's full recipe.

## Reproduce and verify

PROTOCOL.md and CNN_REPLICATION_PROTOCOL.md state settings, known prior results and stopping rules. Scripts: boundary.py/verify_boundary.py; scale_pilot.py/verify_scale.py; cnn_replication.py/verify_cnn.py. Use run_with_workspace_storage.ps1 and D:/iaifi_env/Scripts/python.exe. Runners refuse to overwrite output folders. Every model, score array, noise seed/hash, snapshot, prediction and audit is saved in boundary_v1,scale_v1,cnn_replication_v1. All independent verifiers passed; CNN pixel inference audit samples first128images at3levels for all6models and replays all saved-code risks/hash records. It does not claim full inference replay for every pixel-corrupted image.

Existing experimental records and claude_agent are untouched. Full derivations and results appended to research_notes/volume2.tex and output/overleaf/monosemanticity_notes/main.tex; compiled PDFs and Overleaf package updated. See TEACHER_REVIEW.md for scientific limits and stopping decision. No NCSA access was needed for this bounded batch.


## 17 October 2026: Dispute-plan Week 1 A1 only

Completed pair reference checks and the per-concept pentagon/omission radii in concept and code spaces under both resource conventions. Pentagon isolated-state concept radius is 1/sqrt(10); code radius is 1/2 at equal amplitude and 1/sqrt(10) at equal energy. Retained mono is 1/2 in both spaces. Omitted concepts, wrong states and exact threshold ties remain explicit. Independent replay and 80 minimum-norm solves pass. Code and small tables are in team PR https://github.com/msyvr/iuha/pull/1 on nil-research, not merged. Full derivation is in Volume II Section 8.55 and Research Notes Appendix A, with paste-ready local TeX. Live Overleaf remains to be updated by pasting that section. See project1_toy/week1_a1_20261017/DELIVERY.md. No A2/A3 or other-track work was performed; no Google Doc changed. A1 stops here.
