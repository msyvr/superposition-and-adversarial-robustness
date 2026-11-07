# Week 4 A8: paper-form penalty check

The dated protocol in `docs/prereg.md` fixes two run-0 models, two SAE seeds per model, and lambda 0.4 in the code's mean-loss convention. The four fits use the shared `count.py` and stop at its existing patience/epoch cap. The output compares the ratio of the two means with C6's lambda 0.1 ratio and Figure 8b's reading.

| Training epsilon | Seed 1001 | Seed 1002 | Mean effective count |
| --- | ---: | ---: | ---: |
| 0 | 20.9891 | 20.7741 | 20.8816 |
| 0.03 | 83.3142 | 86.6377 | 84.9759 |

The ratio is **4.0694** at lambda 0.4, compared with **5.52** at lambda 0.1 and **2.80** in Figure 8b. It moves toward the published ratio, with a remaining gap of about 1.27. This is one model pair and two SAE seeds per model. A8 uses the local RTX 3050 and the C6 reference uses a Colab A100. Both use FP32, the same C1 extraction recipe and Torch 2.11.0+cu130. The comparison supports a role for the penalty convention, with hardware and finite-fit variation as limitations. The four-fit check stops here for Monica's judgment on any sensitivity analysis.

`a8_outcome.json` records all four fit outcomes. Protocol commit `7f1a2b7` and the tensor hashes were pushed before fitting. The ratio replays from the four saved counts.

`run.py extract` uses C1's image order, model loader and activation extractor with both TF32 flags off. It pins the checkpoint and C1 summary revision. The inputs were re-extracted on a local RTX 3050 with Torch 2.11.0+cu130. Both image fingerprints match C1, both shapes are 10,000 by 512 by 16, and mean norms agree with C1 within 8e-8. The re-extracted tensors have their own hashes in `input_manifest.json`. The experiment records the local GPU and Torch version alongside its fit records.

Run `python scripts/exact/week4_a8/run.py extract --work PATH --token-file PRIVATE_TOKEN_PATH` in a CUDA environment with the C1 dependencies. The fit command is `python scripts/exact/week4_a8/run.py fit --work PATH --protocol-commit COMMIT`. It checks the dated protocol, pinned source, input manifest and actual tensor bytes before fitting. It retains completed fits for recovery within the same protocol. Use workspace storage for model downloads, activation tensors and caches.
