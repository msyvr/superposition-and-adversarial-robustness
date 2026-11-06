# Matched training/evaluation frequency test

Before running: test whether three separately trained CNN pairs yield quantitatively predicted detection boundaries when p_eval=p_train. This closes the specific gap left by the earlier fixed-p_train=.2 frequency-shift heatmaps. Allfive features still have the SAME independent probability; heterogeneous p_i, correlation and importance are not varied.

## Fixed design and resource convention

Frequencies .10,.20,.40. Reuse the completed .20 pair from task_learned_visual_20261009, with its unchanged heads/thresholds/normalizers. Train additional shared/mono pairs at .10 and .40, using the same64training/32calibration backgrounds, initial encoder weights seed20261110, minibatch seed20261111, architecture, unit-head family, five-task/two-task weighted BCE, Adam.005,batch128,80epochs,finaliterate,max300seconds/model as the .20 protocol. No code-coordinate targets or training noise. Training weights, centering/energy normalization, affine fits and calibration weights now use each pair's p_train. Centered training signal energy2 for both models at each training frequency, not dictionary energy. No changes to architectures, controls, omitted mono defaults or surrogate objective. Omitted concepts stay absent; all three chosen p are below.5.

The .20 model is reused rather than retrained; its earlier outcomes are known. New .10/.40 model performance and new common test backgrounds are unknown before prediction. This is a follow-up after the .20 result, not an independently conceived confirmatory study. One initialization; no p-grid extension or seed search.

## Frozen predictions and fresh test

Use a NEW common set of128official-test backgrounds selected by seed20261120 excluding test IDs of visual_detection_boundary_20261008,visual_learned_boundaries_20261009 and task_learned_visual_20261009. Development sets unchanged. Render all32states with seed20261121. Freeze every trained/reused model, detector, normalizer, affine fit and clean-calibration curve/root before rendering/scoring newtest images. Primary predictor uses actual calibration margins and actual head norms in the Gaussian identity. Training-only affine approximation is a secondary prediction and may fail; it cannot replace the primary gate. No threshold tuning after freeze. No censoring of completed model pairs due to missing calibration crossing.

Grid same124positive noise levels .005:.005:.400,.425:.025:1.500, plus clean evaluation. Use16pairedGaussian draws per state/background, seed20261122 shared across allsix models. Weight each pair's held-out errors with its own p_eval=p_train. This is a discrete three-training-frequency map, not a dense phase diagram and not a p_eval-only frequency-shift sweep.

## Success and stop criteria

Perfrequency require negative clean shared-minus-mono gap, calibration-predicted and observed negative-to-positive crossing on fixed grid, and root within.025 of observed bracket midpoint. Supporting full-curve tolerance .03 summed errors. Report missing/noncrossing cases explicitly. Require allthree to pass before claiming transfer at allthree chosen training frequencies. No monotonic crossing order assumed. Keep all points, raw losses, coefficients and histories. Bootstrap512pairedbackground draws,seed20261123 across frequencies; require95% resolution for midpoint intervals; distinguish conditional background uncertainty from model-seed variation.

Independent saved-weight inference, source/model/prediction hashes and timing, split exclusions, rawlossreplay, Gaussian active/inactive identity, normalizer energy and bootstrap are verified. Stop after four new CNNs and one held-out evaluation, whatever outcome. Document before considering mixed feature frequencies or additional p values. Mathematics is the reused conditional risk identity; no new general theorem or novelty guarantee.
