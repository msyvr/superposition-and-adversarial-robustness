# Independently checked claims

| Claim | Committed result | Replay script | Checker | Status |
| --- | --- | --- | --- | --- |
| B9's FPD and squared-dot interference each satisfy the registered toy scale-artifact rule. | `scripts/toy/week3_b9/outcome_fpd.json` and `outcome_interference.json` at b8ad1a8 | `scripts/exact/week5_a4/replay_toy.py` | Indranil, assisted by a coding agent | Scientific fields reproduce within 3.47e-18. |
| B9's raw and rescaled count gaps are about -0.72, versus -4.69 for stored count. | `scripts/toy/week3_b9/outcome_count.json` at b8ad1a8 | `scripts/exact/week5_a4/replay_toy.py` | Indranil, assisted by a coding agent | Scientific fields reproduce within 2.22e-16. |
| B9's eleven figures regenerate pixel for pixel from the saved readouts with the committed code. | `scripts/toy/week3_b9/figures/` at b8ad1a8 | `scripts/exact/week5_a4/replay_toy.py` | Indranil, assisted by a coding agent | All eleven replayed images match pixel for pixel in the checked plotting environment. |

These three rows report a replay of B9's code from its committed inputs. They check that the saved outputs follow from that code and those inputs; they do not independently validate the measure definitions or plotting logic.

The saved replay report is `scripts/exact/week5_a4/verification.json`. These checks reuse saved readouts and run no new fits. Set (c)'s measurement-result check follows its owner's committed results.

## November 17, 2026: Track A manuscript source map

From my agent: the following rows map the AI-assisted Track A prose transferred to shared Overleaf on November 17. “Checked” means arithmetic/source replay, not independent validation of a metric's scientific interpretation. Author/mentor manuscript review remains required. Paper text stays in Overleaf, per the drafting guide.

| Claim / manuscript location | Committed result | Replay / definition | Checker and scope |
| --- | --- | --- | --- |
| Toy setup: 100 features, 20 dimensions, 30 sparsities, ten restarts; 26 retained sparsities. | `scripts/toy/week3_b8/readouts_standard.json`, `scripts/toy/week3_b9/outcome_fpd.json` (#26) | `scripts/exact/week6_a4/audit_toy_text.py` | Indranil with coding-agent assistance; settings and retained indices checked. |
| FPD adversarial minus standard -0.415454677 [-0.421705667,-0.409203687]. | `scripts/toy/week3_b9/outcome_fpd.json` (#26) | `scripts/exact/week6_a4/audit_toy_text.py` | Independent Welch arithmetic from saved restart values; use 0.4155 for the positive magnitude, not double-rounded 0.416. |
| Squared-dot interference decrease 0.004108, interval [0.004032,0.004185]. | `scripts/toy/week3_b9/outcome_interference.json` (#26) | Same independent Welch replay | Indranil with coding-agent assistance; reproduced from per-restart values. |
| Vulnerability adversarial minus penalty +0.0167364 [+0.0158978,+0.0175750]; penalty minus standard -0.0422199 [-0.0430163,-0.0414234]. Both registered weight outcomes are scale artifact. | Both B9 weight outcome files (#26) | Same independent Welch replay; `src/iuha/decision.py` | Numerical check and existing rule, scoped to registered toy readout. |
| Toy count gaps about -0.72 raw/rescaled versus -4.69 stored; saturation near 40 at high sparsity. | `scripts/toy/week3_b9/outcome_count.json` and B8 readouts (#26) | `scripts/exact/week5_a4/replay_toy.py` (#70); B9 figures | Code/input replay, not validation as a feature inventory. |
| After energy matching, standard detector error is lowest at all four coordinate-noise levels; adversarial-minus-penalty intervals include zero. | `scripts/exact/week3_a2/summary.json` (#31) | `scripts/exact/week3_a2/summarize.py` | Existing reviewed result; different detector/cosine stored-set denominators and noise convention retained in toy account. |
| FPD scales as t squared, squared-dot interference as t to the fourth. | `scripts/exact/week3_a1/` (#47); definitions in `src/iuha/toy/` | Algebra under uniform W scaling | Existing identity, not a new theorem. |
| Count objective scale--penalty identity and registered mean agreements 0.63, 1.70, 2.16 percent. | `docs/prereg.md`; `scripts/set_b/week3_c4/p5_counts.csv` (#33); `scripts/exact/week4_sae_scale_validation/` (#30) | P5 report; corresponding-parameter algebra | Registered premise, not a guarantee of separate Adam trajectories. |
| Constructed-case exact radii depend on state, perturbation space and resource convention. | `scripts/exact/week1_a1/radii.json` (#5); `scripts/exact/week2_a1/` (#9) | `scripts/exact/week1_a1/verify.py` | Existing reviewed exact calculation; wrong decisions/ties have zero radius. |
| Constructed fitted counts barely change under shrink; pentagon TopK shrink response has finite-budget bias-step explanation; count shrink and pentagon rotation/drop predictions fail. | `scripts/exact/week3_a1/figure1.csv` and README (#47) | Committed figure script and mentor-reviewed caveats | Report failures explicitly; do not relabel optimizer observation as prospective success. |
| Twenty-model primary count R_P 163.27 [143.69,182.85], R_G 147.83 [130.49,165.18], rescale share 9.5 percent; remains. | `scripts/set_b/week5_c5/c4_primary_t4x5_ref.json` (#69) | `c4_primary.py`; `scripts/set_b/week4_b2/b2_recheck.py` (#73) | Existing three-route recheck; twenty networks, eighteen residual df. |
| CIFAR-10 TopK rises; 150-epoch refits retain direction. Run 3 endpoint ratios 5.27 to 6.43 standardized, 4.71 to 5.98 rescaled. | `scripts/set_b/week5_b2/` (#72); `scripts/set_b/week4_b2/` (#52) | Committed summaries and late-decline checks | Longer-fit evidence on endpoint pairs, not a claim that every fit converged. |
| Three-run clean-count calibration attributes 2.5 percent of observed endpoint change to P5's scale curve. | `scripts/set_b/week4_c3/c3_calibration.json` (#36) | `c3_calibration.py` | Different estimand and model count from primary slope share. |
| Twelve-model paper-form penalty sensitivity at code lambda0.4: remains, 27.0 percent slope share. | `scripts/exact/week4_a8_full/results/a8_full_c4.json` (#50) | `scripts/exact/week4_a8_full/verify_results.py` | Regenerated attack/activation sample disclosed; primary unchanged. |
| Mean removal: centered slope121.90 [101.92,141.88], paired change-41.37 [-47.85,-34.88], normalized reduction25.3 percent; count-unit endpoint rise265 raw versus312 centered. | `scripts/exact/week5_a5/results_20/mean_removed_slopes.json` and `mean_removed_counts.json` (#65) | `scripts/exact/week5_a5/verify_results.py` | Exploratory, twenty models; centering changes the baseline; no unique geometric cause proved. |
| Preliminary ImageNet ResNet-50 TopK has about1 percent endpoint fall but no supported trend. | `scripts/set_a/week3_c7/` (#54), `scripts/set_a/week5_b2/` (#67) | Series report and late-decline review | One checkpoint per radius, four-point descriptive trend. |
| Preliminary ImageNet ResNet-18 TopK remains: R_P-0.02488 [-0.04730,-0.00247], R_G-0.02632 [-0.04631,-0.00633]; count not reproduced. Mean-norm ratio0.82. | `scripts/set_a/week5_resnet18/outcome.json` (#78, merged727144b) | `report.py`, `verify.py`, independent SciPy regression | No formal cross-series sign call; one network per radius; chronology and post-observation no-refit decision disclosed. |
| Matched NCSA baseline at three runs preserves count/TopK classifications; five-run baseline has its own convergence review. | `scripts/set_b/week4_c4/c4_primary_ncsa_ref.json` (#64); #79 open at this snapshot | Three-route recheck (#73) | Do not mark five-run TopK final on the basis of the older baseline check. |
| Set(c) independent arithmetic/source check agrees; non-robust TopK instability remains a caveat. | `scripts/exact/week5_a4_set_c/verification.json` (#77); set(c) results (#75) | `scripts/exact/week5_a4_set_c/verify.py` | No claim that numerical agreement resolves fitting instability. |

The currently available shared manuscript still has other owners' placeholders. This map covers the available Track A and toy prose; a final whole-paper claims pass must be repeated on the assembled draft. Proposal-only weeks7--10 comparisons are not empirical findings and are not registered by this table.

## Set (c): arithmetic and saved-source check

| Claim | Source | Check | Checker | Scope |
| --- | --- | --- | --- | --- |
| PR75's model-level contrasts, Welch intervals, norm ratio and readout summaries recompute from its saved values. | PR75 at d4d7bbe, `scripts/set_c/week5_b3/` | `scripts/exact/week5_a4_set_c/verify.py` and `verification.json` | Indranil, assisted by a coding agent | Independent interval arithmetic; 72 fields agree within 5.684e-14. Thirty pinned Hub count/TopK records match the CSV. This does not establish convergence of the unstable non-robust k=16 fits. |
