# Week 2, task B1: the standard arm on the full grid

## Week 1's corrections, confirmed

`src/iuha/toy/` carries week 1's four corrections to Brokttv's code (week 1, B2). Each, with the line that implements it at commit `517f02d` (none of these files has changed since):

| Correction | Where |
| :-- | :-- |
| Amplitudes drawn independently of presence, uniform on [0, 1] | `src/iuha/toy/data.py:33` draws the amplitudes and `data.py:34` draws presence, each its own `torch.rand`; `data.py:35` multiplies them. Brokttv drew one number for both, so present amplitudes were uniform on (S, 1]. |
| FPD divided by 20, with feature i as `w[:, i]` | `src/iuha/toy/utils.py:46` divides ‖W‖²_F by `model.w.shape[0]`, the hidden width, 20. W is created 20 × 100 at `src/iuha/toy/model.py:37`, so feature i's direction is the column `w[:, i]`: it encodes at `model.py:41` and decodes at `model.py:42`, and the interference's Gram matrix is WᵀW at `utils.py:52`. |
| Adam without weight decay | `src/iuha/toy/experiment.py:41`, `torch.optim.Adam(model.parameters(), lr=learning_rate)`; Adam's weight decay defaults to 0. Brokttv used AdamW, whose default is 0.01. |
| Inputs as Section 3.1 states | `src/iuha/toy/data.py:40-43` (`fresh_batches`) yields a new batch from `create_data` at every step; `src/iuha/toy/experiment.py:61` makes that generator for the config's 150,000 steps, and `experiment.py:65` trains the standard arm on it. Each of the 100 features is zero with probability S (Section 3.1.1); no section fixes a training set, and Section 3.1.4 counts training in steps. Brokttv trained on a fixed set of 5,000 inputs. |

Each is tested in `tests/test_toy.py`: `test_amplitude_is_uniform_on_zero_one_independent_of_presence`, `test_fpd_divides_by_hidden_width`, `test_optimizer_is_adam_without_weight_decay`, and `test_training_draws_fresh_inputs_each_step`. `src/iuha/toy/__init__.py` lists these and the ten other changes found in week 1.

**Week 1's restart-0 numbers.** The committed dry run (`scripts/toy/week1_b3/toy_dry_run_results.json`) was computed on the corrected code, in the same commit as the corrections. `rerun_dry_run.py` retrains one of its four models, the standard arm at S = 0.9, on this branch: its FPD, interference, and clean and attacked error match the committed values exactly (`rerun_dry_run.json`). One run of `scripts/toy/week1_b3/toy_dry_run.py` wrote all four rows, so the other three came from the same code. No committed number predates the corrections; any restart-0 number computed before them and posted elsewhere is discarded.

## The grid

`standard_grid.py` trains the standard arm at each of the 30 sparsities of the grid, restarts 1 to 10, with every value from `config.toml`'s `[toy]` section. Each model is seeded by its restart, so a model is the same whichever process trains it. Its measuring inputs come from seed 1,000,000 + restart.

```
uv run python scripts/toy/week2_b1/standard_grid.py
```

It trains on 8 CPU processes by default (the machine's cores minus two; `--workers` changes it). Each model takes about 2.3 minutes alone on one thread and about 3.5 minutes with eight running at once, so the grid takes about two hours on an 8-core laptop. A model whose file exists is not retrained, so an interrupted run resumes when started again. Every saved file is checked before any training starts: one trained with other settings, or for another job (for example another sparsity, if the grid changed), is refused. `--steps` and `--restarts` are for quick checks, and need their own `--checkpoints` and `--out`.

**Weights.** Each model's W and b go to `checkpoints/toy/standard/s{sparsity index}_r{restart}.npz` (never committed), and the folder is in the track's private Kaggle dataset, [`edaraumamaheswar/iuha-toy-checkpoints`](https://www.kaggle.com/datasets/edaraumamaheswar/iuha-toy-checkpoints), uploaded on 25 October 2026. Each row of `standard_grid.json` gives its file's sha256, so a downloaded copy can be checked. Week 2's A1 uses the restart-1 model at S = 0.9, `s29_r01.npz`.

**Readouts**, per model, from the proposal's Toy sweep, restricted to those that need only the standard arm:

- the stored count, the number of columns with norm at least 0.5 (`stored_norm` in the config);
- FPD;
- squared-dot interference, and fixed-energy interference (the same over the square of the mean squared column norm);
- the worst-case cosine M_i = G_ii / √(Σ_j G_ij²), as its mean over stored features (week 3, A2's summary; the per-feature values follow from the saved W);
- the hidden code's mean norm and its 20 per-unit standard deviations, on 102,400 clean inputs at the model's sparsity, drawn from the measuring seed with nothing drawn between batches. Week 1's `measure()` draws attack noise between batches, so its inputs match these in the first batch only. The per-unit values depend on the hidden basis: replacing W by RW for an orthogonal R leaves the model unchanged and changes them, so compare them across models with care.

The code is `src/iuha/toy/readouts.py` (tested in `tests/test_toy_readouts.py`), `src/iuha/toy/sweep.py` (`tests/test_toy_sweep.py`), and this folder's script (`tests/test_toy_standard_grid.py`).

**Results.** `standard_grid.json` holds every model's readouts and its weight file's sha256 (which ties each row to the copy on Kaggle), the settings, the commit the readouts ran from, and each readout's mean and standard deviation over restarts at each sparsity. `standard_grid.csv` holds the same per-model rows, one per model.

**Not here.** Vulnerability is read in week 3 (B4), beside the other arms. P4 and the superposition range are B2, from this file's FPD. The autoencoder count and P3 are B3. Its global rescale uses this file's mean code norm at each sparsity.
