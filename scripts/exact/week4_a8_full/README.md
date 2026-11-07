# A8 three-run paper-form sensitivity

Use the committed dated protocol and the existing C1 dependencies on one GPU platform. Set HF_TOKEN privately or pass a token file. Choose a dedicated work directory and place caches and temporary files on the research disk.

    uv run --with torchvision --with nnsight --with huggingface_hub python scripts/exact/week4_a8_full/run.py --work PATH_TO_WORK

The runner reuses C1 model loading, attack generation, row sampling and count code. It pins the model and C1 metadata revision and reads C1's committed T4 rescale references. Model-level files allow completed work to resume with the same provenance. The output records 96 fits across 12 models and C4's count decision at the alternate penalty. Report it beside the registered C4 count row.

## Completed twelve-model sensitivity

All 96 fits completed on the RTX 3050 in full FP32 from approved
protocol commit `94966be`. The code penalty 0.4 corresponds to the
paper's summed-form penalty 0.1 at this layer.

| Code penalty | Raw slope [95% t interval] | Rescaled slope [95% t interval] | Paired raw minus rescaled [95% t interval] | Share | C4 count outcome |
| --- | --- | --- | --- | ---: | --- |
| 0.1, registered | 157.88 [129.72, 186.03] | 142.80 [118.03, 167.57] | 15.08 [11.08, 19.08] | 9.6% | remains |
| 0.4, sensitivity | 105.11 [80.04, 130.17] | 76.72 [57.39, 96.05] | 28.39 [21.91, 34.86] | 27.0% | remains |

Global rescaling attenuates more of the normalized slope in the
paper-form row, while the rescaled slope stays positive. Counts in
each condition are normalized by their own epsilon-zero mean. The
registered row is copied from C4 #43 at `2f4ef4f`.

The sensitivity and registered rows span RTX 3050 versus C1's A100,
with regenerated activations and PGD inputs in the sensitivity row.
Each raw/rescaled comparison within the sensitivity row shares
the same input tensors. The maximum regenerated mean row-norm
differences from C1 are 8.71e-8 clean and 1.77e-4 adversarial.
Those norm checks do not establish input identity. The different
rescale shares are descriptive, with no new between-penalty test.

![A8 count sensitivity by code penalty](results/a8_penalty_sensitivity.png)

The horizontal axes show training epsilon and the vertical axis
shows count divided by its condition's baseline mean. Dots represent
individual models and lines show the fitted slopes. All model means,
fit settings, norm references and the independently replayed slopes
are in `results/`. To replay:

    python scripts/exact/week4_a8_full/verify_results.py scripts/exact/week4_a8_full/results scripts/exact/week4_a8_full/results/c4_primary_t4_ref.json PATH_TO_OUTPUT
