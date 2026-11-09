# Track A1: pentagon worst-case L2 radii

This is the Week 1 exact-analysis task, not a training experiment or the three-arm toy sweep. It uses the notes' fixed midpoint detectors and reports the perturbation spaces separately.

## Main result

For each non-omitted concept, at x=0 (target absent) or x=e_i (only target present):

| Code | Resource convention | M_i | Concept-space radius | Code-space radius |
|---|---|---:|---:|---:|
| Antipodal pair | Equal stored amplitude | 0.707107 | 0.353553 | 0.500000 |
| Antipodal pair | Equal total energy | 0.707107 | 0.353553 | 0.353553 |
| Pair omission, retained concept | Either | 1.000000 | 0.500000 | 0.500000 |
| Pentagon, each of five concepts | Equal stored amplitude | 0.632456 | 0.316228 | 0.500000 |
| Pentagon, each of five concepts | Equal total energy | 0.632456 | 0.316228 | 0.316228 |
| Pentagon omission, retained concepts 1 and 2 | Either | 1.000000 | 0.500000 | 0.500000 |

The per-concept CSV states each exact binary input and its thresholds. Concept numbers in tables are one-based; stored indices in config.toml are zero-based.

Omitted concepts are always predicted absent. At x=0 they stay correct under every attack, so their radius is infinite. At x=e_i they are already wrong, so their operational radius is zero. Their M_i is undefined. An infinite radius of a constant output must not be read as successful concept storage.

## Definitions and derivation

Encode h=W x. For a nonzero column w_i, the unit-score detector is v_i=w_i/||w_i||, with threshold ||w_i||/2 and strict positive decision. Equivalently, the tied score w_i^T h has threshold ||w_i||^2/2. For label y_i=2b_i-1 and a correctly classified state, the L2 radii are

    concept radius = y_i ((G b)_i - G_ii/2) / ||G_i:||_2
    code radius    = y_i ((G b)_i - G_ii/2) / ||w_i||_2

where G=W^T W. Already wrong states have radius zero. At x=0 and x=e_i these reduce to M_i/2 and ||w_i||/2. These are distances/infimum failure budgets, with boundary equality handled by the strict threshold rule. See the editable notes for the full proof and explicit extremal perturbations.

The pentagon is a tight frame: W W^T=(5 a^2/2) I_2, where a is its column norm. Hence ||G_i:||=sqrt(5/2) a^2, so M_i=sqrt(2/5). This gives concept radius 1/sqrt(10). Equal amplitude means a=1, total energies 5 versus 2. Equal total energy means a=sqrt(2/5) versus mono column norm 1, both energies 2.

Section 14 also evaluates M_i at x=e_i with a ZERO threshold. That gives radius M_i, not M_i/2. The Week 1 reference numbers instead use the MIDPOINT thresholds from the detection sections. This threshold distinction is explicit; no discrepancy is concealed by changing the formula.

## Reproduce

From the team repository root, after `uv sync --locked`:

```sh
uv run python scripts/exact/week1_a1/compute.py
uv run python scripts/exact/week1_a1/verify.py
```

Settings are read from `[track_a.a1]` in root config.toml through iuha.config.load(). No random seed, data download, GPU or checkpoint is needed. Only this directory's computed result files are regenerated.

## Outputs

- `pair_radii.csv`: 16 rows, both budgets, both codes, each concept, absent/isolated-present states.
- `pentagon_radii.csv`: 40 rows for the assigned five-concept comparison.
- `pentagon_all_states.csv`: all 640 concept/state/model/budget combinations, a finite audit of state dependence.
- `radii.json`: identical results, dictionaries, settings and source hashes. Infinity is stored as the string `inf`, not invalid JSON; undefined quantities are null.
  Source fingerprints normalize CRLF to LF. The config fingerprint hashes only the parsed, key-sorted A1 settings.
- `verification.json`: independent tied-score replay, 60-digit algebraic sign checks, and 80 SLSQP minimum-norm boundary solves on the main tables. The exact inequality and attaining perturbation provide the proof; solver agreement alone would not.

## Limits and stopping decision

The attacks are unrestricted in R^n before encoding or R^m after encoding; labels stay fixed. The result is not a certificate for nonnegative/binary-constrained attacks, image pixels or a learned CNN. Radius depends on state: at the all-present state, the pentagon sums to zero and misses every present concept. At 20 exact detector/state pairs per budget, the pentagon score equals its threshold; these have zero radius. The full-state table retains these cases.

These are standard linear-radius identities specialized to the assigned codes. They do not establish that adversarial training changes superposition or resolve the published measurement dispute. A1 stops after the checked tables and notes integration; Tracks A2, A3 and B-D are untouched.
