# Week 3 A1 constructed-case readouts

Figure 1 compares the exact weight readouts with the two fitted SAE measures on the saved pentagon and trained toy. Each base has three paired interventions: uniform shrinkage, reduced overlap by rotation, and dropping a feature. The figure plots changed minus base. Dots for fitted measures pair the same SAE seed, and black marks show means. The seed spread describes variation in fitting a fixed code.

## Inputs and fit settings

- The source is the saved Week 2 A1 output specified in `config.toml`. The exporter checks the source weights and records their hashes in the plan. It draws 10,000 rows per base with seed 2026102803, reusing the concept samples across all four cases for that base.
- The pentagon has five concepts in two dimensions with independent binary presence at probability 0.2. The toy has 100 concepts in 20 dimensions with independent presence at probability 0.1 and uniform active amplitudes.
- We fitted both measures on raw activations so the scale intervention reached the fit. The count dictionaries had 10 and 200 atoms. TopK used k=1 with 16 and 160 latents, following the November 2 section, and all 50 epochs, following the shared stopping-check budget. Both measures used seeds 1001–1005. Execution used CPU Torch 2.14.1+cpu with two OpenMP and MKL threads.
- The fit records identify the pre-fit code commit and activation hashes. The committed inputs are the small execution plan and fit records. The generated activation arrays can be recreated from the A1 source.

## Results

- Halving the weights reduced FPD and squared-dot interference and left fixed-energy interference unchanged in both cases. The effective-count changes were +0.00180 for the pentagon and −0.000121 for the toy, with little movement at the original counts of about 4 and 40.
- Pentagon TopK error rose by 0.01063 on average under scale reduction, from 0.02737 to 0.03801, with all five differences positive. Rotation and dropping also raised the mean error, with mixed seed directions. The toy scale and rotation changes were about +0.0000064 and −0.0000121. Dropping lowered the toy error by 0.000512, with all five differences negative.
- The effective count fell when a feature was dropped in both cases, by 0.122 for the pentagon and 0.0197 for the toy. Pentagon rotation raised the mean by 0.407, concentrated in two of the five fits. The toy rotation mean changed by about +0.000066.
- Training loss declined from epoch 41 to 50 in 34 of 40 TopK fits. The toy declines ranged from about 0.54% to 0.59%. Pentagon changes ranged from a 14.55% increase to a 19.96% decrease. These are finite-budget errors, and the late losses do not establish convergence. We stopped at the specified 80 fits.

## Registered predictions and the finite-budget exception

| Code and change | FPD | Squared-dot interference | Fixed-energy interference | Effective count | Normalized TopK error |
| --- | --- | --- | --- | --- | --- |
| Pentagon shrink | Fell, as predicted | Fell, as predicted | Unchanged, as predicted | Predicted fall absent, all five differences positive | Rose at 50 epochs. See optimizer check below |
| Toy shrink | Fell, as predicted | Fell, as predicted | Unchanged, as predicted | Predicted fall unsupported, differences near zero and mixed | Near zero, consistent with the unchanged prediction |
| Pentagon rotation | Unchanged, as predicted | Fell, as predicted | Fell, as predicted | Rose, with direction left open | Predicted fall absent, mean rose and seeds were mixed |
| Toy rotation | Unchanged, as predicted | Fell, as predicted | Fell, as predicted | Near zero, with direction left open | Mean fell by about 0.000012, with mixed seeds |
| Pentagon drop | Fell, as predicted | Fell, as allowed | Fell for this feature | Fell, as predicted | Predicted fall absent, mean rose and seeds were mixed |
| Toy drop | Fell, as predicted | Fell, as allowed | Fell for this feature | Fell, as predicted | Fell in all five seeds, as predicted |

In every base and shrunk count fit, the pentagon had four firing atoms
and the toy had 40. This is consistent with the activity-count saturation
seen in P3.

![Constructed-case Figure 1](figure1.png)

**Figure 1.** Changed minus base for each readout, with paired SAE-seed
dots and mean marks. The pentagon TopK increase under shrink is a
finite-budget optimizer effect. The registered scale invariance concerns
corresponding minimizers. The plotted fits use the original shared
learning rate and 50 epochs.

In Monica's review check, under activation scaling by t, the initial
mapping scales the encoder and pre-encoder biases by t and leaves the
weights in correspondence. Equal Adam learning rates give the biases
roughly equal absolute steps, so for t=0.5 the steps are about twice as
large relative to the shrunk data. Setting only the shrunk biases'
learning rate to t times the original rate reduced the paired TopK
differences to within 0.00002 on four seeds and 0.0003 on the fifth.
The review also observed that longer training reduced the original
gap. These checks are supplementary review evidence. The 80 plotted
fits retain their original settings. This does not change the primary,
which uses standardized and globally rescaled activations.

## Reproduction

Set `A1_RESULTS` to the saved Week 2 A1 JSON and use fresh output paths for regenerated inputs and the figure. The committed fit records can be passed directly to the collector to replay the summary and figure without refitting.

```sh
uv run --locked python scripts/exact/week3_a1/prepare.py prepare --a1-results "$A1_RESULTS" --out results/week3_a1_inputs
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python scripts/exact/week3_a1/measure.py --plan results/week3_a1_inputs/jobs.json --out results/week3_a1_fits
uv run --locked python scripts/exact/week3_a1/prepare.py collect --plan results/week3_a1_inputs/jobs.json --measurements results/week3_a1_fits/measurements.json --out results/week3_a1_summary.json
uv run --locked python scripts/exact/week3_a1/figure.py --a1-results "$A1_RESULTS" --measured-summary results/week3_a1_summary.json --out results/week3_a1_figure1.png --table results/week3_a1_figure1.csv
```
