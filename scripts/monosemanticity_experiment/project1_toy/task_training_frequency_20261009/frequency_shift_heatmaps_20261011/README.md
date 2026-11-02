# Three CNN training-frequency heatmaps

Analysis question: show evaluation-frequency/noise boundaries for each existing trained model pair. Link to Project 1: unchanged conditional-state risk calculation. Smallest test: reweight all 32 saved states, without training or changing heads/thresholds. Stop after these displays; extend only if a separate experiment is requested.

Panels train at .10/.20/.40 respectively. Each horizontal axis sweeps p_eval for one frozen pair, NOT p_train. All five concepts share p_eval independently. Gray dotted line marks p_eval=p_train. Vertical axis is Gaussian code noise. Blue favors sharing; red favors mono. Black is calibration-margins equality; green is the training-only additive approximation, including its known .20 failure. Common color limits ±1; saturation is display clipping only.

Raw colors use archived state/background error counts averaged over backgrounds, then weighted by each Bernoulli state probability. Curves use fixed calibration codes or training affine codes; no test tuning. These new full-frequency plots are post hoc analyses, not newly preregistered predictions or new experiments. Matched slices reproduce archived arrays within 1e-14. All original records are untouched. At evaluation p>.5, the absent-output mono comparator is not the best prior constant.

Reproduce: run make_heatmaps.py through run_with_workspace_storage.ps1; it refuses to overwrite this output folder. Files: per-model PNGs, combined PNG, heatmap_values.npz and verification.json. No extra experiments are indicated by these figures.
