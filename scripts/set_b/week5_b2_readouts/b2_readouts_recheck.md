# Week 5 B2: sets (a) and (b)'s robustness readouts, rechecked from committed files: they agree

Checks passed: 23 of 23.

| Check | Result |
| --- | --- |
| set (b): twelve models, three per ε | pass |
| set (b): the CSV holds the JSON's numbers | pass |
| set (b): every accuracy is a whole number of images | pass |
| set (b): each noise norm is σ × the mean input norm | pass |
| set (b): clean accuracy equals week 4 C2's | pass |
| set (b): the PGD-20 column is week 4 C2's | pass |
| set (b): the .md prints every model's numbers | pass |
| set (b): the .md's mean at ε = 0 is the three runs' mean | pass |
| set (b): the README's mean at ε = 0 is the three runs' mean | pass |
| set (b): the .md's mean at ε = 0.01 is the three runs' mean | pass |
| set (b): the README's mean at ε = 0.01 is the three runs' mean | pass |
| set (b): the .md's mean at ε = 0.02 is the three runs' mean | pass |
| set (b): the README's mean at ε = 0.02 is the three runs' mean | pass |
| set (b): the .md's mean at ε = 0.03 is the three runs' mean | pass |
| set (b): the README's mean at ε = 0.03 is the three runs' mean | pass |
| set (a): four models, ℓ2 ε = 0, 1, 3, 5 | pass |
| set (a): the CSV holds the JSON's numbers | pass |
| set (a): every accuracy is a whole number of images | pass |
| set (a): each noise norm is σ × the mean input norm | pass |
| set (a): clean accuracy equals week 3 C6's top-1 | pass |
| set (a): the PGD step is 2.5 ε / steps | pass |
| set (a): the .md prints every model's numbers | pass |
| set (a): the README prints every model's numbers | pass |

**Read:**

- `scripts/set_b/week5_c1/noise_accuracy.json` at `7d20359`, SHA-256 `c29929e3e82fd5cd…`
- `scripts/set_b/week5_c1/noise_accuracy.csv` at `7d20359`, SHA-256 `70ef647a1dfa080a…`
- `scripts/set_b/week5_c1/noise_accuracy.md` at `7d20359`, SHA-256 `2ffc68d3e8717108…`
- `scripts/set_b/week5_c1/README.md` at `7d20359`, SHA-256 `7474ae0fe270980d…`
- `scripts/set_a/week5_c3/set_a_robustness_resnet50.json` at `71d2a62`, SHA-256 `159ef8b2fcd6f9fd…`
- `scripts/set_a/week5_c3/set_a_robustness_resnet50.csv` at `71d2a62`, SHA-256 `07bb8fad1c8efbaf…`
- `scripts/set_a/week5_c3/set_a_robustness_resnet50.md` at `71d2a62`, SHA-256 `fcc4a2066438d8e0…`
- `scripts/set_a/week5_c3/README.md` at `71d2a62`, SHA-256 `bab220e040453dcf…`
- `scripts/set_b/week4_c2/manipulation_check.json` at `920ded2`, SHA-256 `0c7db36adcc13c5a…`
- `scripts/set_a/week3_c6/set_a_c6_resnet50.json` at `920ded2`, SHA-256 `162bc2f93a77dba3…`
