# Week 3 C7: P2

Does the standardized TopK error at k = 16 fall from ℓ2 ε = 0 to ε = 5 at set (a)'s deepest stage, as in Gorton and
Lewis's Figure 5? If it does not, and the authors have not said which models they measured, C6's measures and this
check are repeated on the released ResNet-18s, and set (a) uses whichever architecture reproduces the figure.

## Answer: yes, on ResNet-50

| ℓ2 ε | Standardized TopK error, k = 16 |
| --- | --- |
| 0 | 0.19923 |
| 1 | 0.21141 |
| 3 | 0.20488 |
| 5 | 0.19710 |

From ε = 0 to ε = 5 the error falls, 0.19923 → 0.19710 (−0.00213). **P2 is reproduced on ResNet-50, so set (a) uses
ResNet-50 and the ResNet-18 repeat is not needed.**

The fall is small, and the error is not monotonic: it is highest at ε = 1. C6's trend reading of the same values
(decision.py, 2 degrees of freedom) has a slope interval that includes zero. The check here is the task's endpoint
comparison only.

## Inputs and files

C6's results on Hugging Face (`set_a_c6/resnet50/eps_<e>/layer4/topk_standardize.json`, the mean of seeds 1001 and
1002; `scripts/set_a/week3_c6/`).

| File | What it is |
| --- | --- |
| `p2_topk_check.py` | reads C6's four errors, compares ε = 5 with ε = 0, writes the two files below |
| `set_a_c7_resnet50.json` / `.md` | the four errors, the change, the answer and what follows |

From the repository root, with `HF_TOKEN` set (no GPU):

```bash
uv run --with huggingface_hub python scripts/set_a/week3_c7/p2_topk_check.py
```

`--arch resnet18` checks the ResNet-18s once C6 has measured them; `--authors-said` records that the authors named
their models (then no repeat).
