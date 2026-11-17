# Week 5 A4: independent arithmetic and source checks for set (c)

Checked PR #75 at d4d7bbe. An independent Welch-Satterthwaite implementation using SciPy's t distribution, without calling decision.py, reproduces 72 interval fields within 5.684e-14. Readout means/sample SDs, the norm ratio 0.82186465, the six-model rescale reference and raw/rescaled comparison invariance match. Thirty committed small Hub snapshots at the revision in `hub_verification.json` reproduce the count and TopK CSV values.

Reproduce from a repository containing PR #75's commit:

```
git fetch origin pull/75/head
python scripts/exact/week5_a4_set_c/verify.py --repo . --work PATH_TO_WORK
python scripts/exact/week5_a4_set_c/verify_hub_inputs.py --repo .
```

`verification.json` records the independent arithmetic. Snapshot hashes use the original Hub's LF bytes, with CRLF normalized when checking a Git checkout. These are saved-output checks, not another extraction or SAE fit.

Focused tests on the unmodified PR #75 Windows checkout: 24 passed, 2 failed. `pr75_test_diagnosis.json` identifies the CRLF-sensitive decision.py hash and six last-bit interval differences behind strict report equality. Suggested owner fixes: normalize source line endings, and use a justified numeric tolerance while keeping structure exact. Neither changes the scientific result. The failing tests are preserved rather than reported as passing.

The non-robust k=16 fits' dead latents and late loss spikes remain a convergence limitation for mentor review. Stable k=32 results corroborate a direction but do not establish k=16 convergence. No final independent convergence approval is claimed. No new scientific fit or registered-code change is included.
