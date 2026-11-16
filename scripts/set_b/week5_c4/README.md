# Week 5 C4: C1 on runs 3 and 4

Week 4 C1's measurement (`scripts/set_b/week4_c1/c1_measure.py`: the count, the comparison statistic and the TopK
error at layer4.1, with the activation statistics) on set (b)'s runs 3 and 4: the T4 ε = 0 models (week 5 C0) and the
six adversarially trained models (ε = 0.01, 0.02, 0.03; X2), training seeds 45 and 46. With week 4's runs 0–2 these
are the twenty models of the registered five-run result (week 5 C5).

Checkpoint hashes (sha256 of `model.pt`) for the two T4 models trained on Kaggle, which week 5 C0 did not record:
run 3 `1991d75acfc4825952dde76f5790e8ae6c0d87c6e8a70eac5957f024e62742cb`, run 4 `28659702b49ee7deaedc930b1499528711c4efb0758a5c62d9adfbb9d8956be3`. The six adversarial checkpoints' hashes are in #56.

## The five-run reference

At five runs the global rescale's reference is the mean norm of the set's five ε = 0 models (runs 0–4), and the
slopes normalize by the same five (the mentor, November 10). Only the rescaled values depend on the reference, so
the measurement ran in two passes:

- **Pass A** (`--runs 3 4`, reference `t4`): every condition for the eight new models, written beside runs 0–2 under
  Hugging Face `week4_c1/t4_ref/`. The raw and standardized counts, the comparison statistic and the standardized TopK
  error do not depend on the reference, so these are the twenty models' values for every condition but the rescale.
- **Pass B** (`--runs 0 1 2 3 4 --reference t4x5 --conditions rescale --topk-conditions rescale`): the count, the
  comparison statistic and the TopK error rescaled to the five T4 models' mean norm, for all twenty models, under
  `week4_c1/t4x5_ref/`. The reference norms are in `week4_c1/t4x5_ref/reference.json` and
  `c1_rescale_t4x5_ref.json`.

The three-run result stays as computed with the trio's reference (`t4_ref`); week 4's files are unchanged.

## Files

| File | What it is |
| --- | --- |
| `c1_values_t4_ref.csv` / `.md` | the twenty models at layer4.1, every condition, from `t4_ref`: use the raw and standardized counts, the comparison statistic and TopK standardized (their rescale rows use the trio's reference and are not the five-run values) |
| `c1_rescale_t4_ref.json` | the trio reference's rescale inputs, for the same rows |
| `c1_values_t4x5_ref.csv` / `.md` | the twenty models' rescaled values, with the five-run reference: the count, the comparison statistic and the TopK error |
| `c1_rescale_t4x5_ref.json` | the five-run reference: its norms per stage and input, the five T4 models' own norms, and every model's scale factors |

## Checks

- The comparison statistic does not depend on the rescale by construction: its `t4x5` values equal the raw values to
  within 1e-5 relative (the adversarial inputs are remade in each run; for example 448.4287 against 448.4244 at
  ε = 0.03, run 0), and runs 0–2's equal week 4's (for example T4 run 0, 194.86).
- Runs 3 and 4 of the T4 models sit a little below runs 0–2 in the rescaled count (51.37 and 51.27, against 53.25–54.64)
  and the comparison statistic (186.60 and 188.79, against 194.86–195.69).

## Running it

On a GPU (Colab A100-SXM4-80GB, torch 2.11.0+cu130, TF32 off), from the repository root, `HF_TOKEN` set:

```bash
python scripts/set_b/week4_c1/c1_measure.py --groups t4 adversarial --runs 3 4 --stages layer4.1 --topk
python scripts/set_b/week4_c1/c1_measure.py --groups t4 adversarial --runs 0 1 2 3 4 --stages layer4.1 \
    --reference t4x5 --conditions rescale --topk --topk-conditions rescale
```

On Colab, use Colab's own Python with torch pinned to 2.11.0 and `MPLBACKEND=Agg`. The reports (no GPU):

```bash
uv run --with huggingface_hub python scripts/set_b/week4_c1/c1_measure.py --report --stages layer4.1 \
    --runs 0 1 2 3 4 --out scripts/set_b/week5_c4
uv run --with huggingface_hub python scripts/set_b/week4_c1/c1_measure.py --report --stages layer4.1 \
    --runs 0 1 2 3 4 --reference t4x5 --out scripts/set_b/week5_c4
```

`c1_measure.py` gains `--runs` (default 0 1 2, so week 4's commands and reports are unchanged), the `t4x5` and `ncsax5`
references, and `--topk-conditions`. The five-run NCSA baseline (A7's three plus Indranil's NCSA pair, reference
`ncsax5`) follows once the pair's paths are added.

## The NCSA baseline at five runs

The five NCSA ε = 0 models (A7's three and Indranil's pair, runs 3–4, `set_b_ncsa_controls/…/run_<r>/model.pt`),
measured in the same two passes as the T4 models:

- **Pass A** (`--groups ncsa --runs 3 4 --reference ncsa --topk`): every condition for NCSA runs 3–4, under
  `week4_c1/ncsa_ref/`; their raw count and standardized TopK error are the NCSA models' P values.
- **Pass B** (`--groups ncsa adversarial --runs 0 1 2 3 4 --reference ncsax5 --conditions rescale --topk
  --topk-conditions rescale`): the rescale for the five NCSA and fifteen adversarial models, to the five NCSA models'
  mean norm, under `week4_c1/ncsax5_ref/`; these are every model's G values.

| File | What it is |
| --- | --- |
| `c1_values_ncsa_ref.csv` / `.md`, `c1_rescale_ncsa_ref.json` | the NCSA models' runs 0–4 (and week 4's adversarial runs 0–2) under the three-run NCSA reference: use the NCSA models' raw and standardized values; the rescale rows use the trio's reference and are not the five-run values |
| `c1_values_ncsax5_ref.csv` / `.md`, `c1_rescale_ncsax5_ref.json` | the five-run NCSA rescale: every model's G values, the five NCSA models' norms and the reference |

Same platform as the rest of C1 (Colab A100-SXM4-80GB, torch 2.11.0+cu130, TF32 off). `c1_measure.py`'s NCSA group
now covers runs 0–4. The decision.py result is in week 5 C5's README ("A7: the NCSA baseline at five runs").