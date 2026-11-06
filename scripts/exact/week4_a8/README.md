# Week 4 A8: paper-form penalty check

The dated protocol in `docs/prereg.md` fixes two run-0 models, two SAE seeds per model, and lambda 0.4 in the code's mean-loss convention. The four fits use the shared `count.py` and stop at its existing patience/epoch cap. The output compares the ratio of the two means with C6's lambda 0.1 ratio and Figure 8b's reading.

`run.py extract` uses C1's image order, model loader and activation extractor with both TF32 flags off. It pins the checkpoint and C1 summary revision. The inputs were re-extracted on a local RTX 3050 with Torch 2.11.0+cu130. Both image fingerprints match C1, both shapes are 10,000 by 512 by 16, and mean norms agree with C1 within 8e-8. The re-extracted tensors have their own hashes in `input_manifest.json`. The experiment records the local GPU and Torch version alongside its fit records.

Run `python scripts/exact/week4_a8/run.py extract --work PATH --token-file PRIVATE_TOKEN_PATH` in a CUDA environment with the C1 dependencies. The fit command is `python scripts/exact/week4_a8/run.py fit --work PATH --protocol-commit COMMIT`. It checks the dated protocol, pinned source, input manifest and actual tensor bytes before fitting. It retains completed fits for recovery within the same protocol. Use workspace storage for model downloads, activation tensors and caches.
