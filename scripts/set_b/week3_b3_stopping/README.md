# Week 3 B3: the TopK stopping check

Monica's review of PR #22 asks for this before any scientific TopK fit. `stopping_check.py` fits topk.py's autoencoder to one model's activations at one stage: per-channel standardized, k = 16, the two TopK seeds (config.toml `[seeds].autoencoder`'s s1 and s2), all 50 epochs run, and every row scored after each. For each seed it finds the epoch where the registered rule (the reconstruction loss changes by less than 1 percent between epochs) would stop.

The model's error is the mean over its two seeds. So the gap is the mean of the two seeds' differences, error at the rule's epoch minus error at epoch 50, and it is compared with the spread between the two seeds' errors at epoch 50:

- gap within the spread: the 1 percent rule stands;
- gap larger: the dated section proposes a rule (for example, all 50 epochs).

The dated section records the result, with the auxiliary loss and the dead-latent window, before any scientific fit.

## Set (b): one ε = 0 model, layer4.1

The input is P5's clean activations of the ε = 0, run 0 model at layer4.1, `[10000, 512, 16]`, 160,000 rows. They are in the private Hugging Face repository `algoverse-iua/week2-c1-checkpoints` at `week3_c4/p5/cifar10_resnet18/batch128/eps_0.0/run_0/layer4.1/activations_clean.pt`, with sha256 `fcdeb675e82d0aca4eff9877bbafcf2a22d6f58ce000390eee4b39baf023abff` (`scripts/set_b/week3_c4/p5_c1_manifest.json` on main).

```
uvx --from huggingface_hub hf download algoverse-iua/week2-c1-checkpoints \
  week3_c4/p5/cifar10_resnet18/batch128/eps_0.0/run_0/layer4.1/activations_clean.pt --local-dir states/stopping
uv run python scripts/set_b/week3_b3_stopping/stopping_check.py \
  --acts states/stopping/week3_c4/p5/cifar10_resnet18/batch128/eps_0.0/run_0/layer4.1/activations_clean.pt \
  --label "set (b), eps 0, run 0, layer4.1, clean"
```

`stopping_check.json` holds the input's sha256 (check it against the manifest's), the commit, the configuration, each fit's per-epoch reconstruction and auxiliary losses, dead latents and errors, its time, and the summary.

### Result (November 5, 2026)

The rule stops at epoch 16 (seed 1001) and 14 (seed 1002), where the errors are 0.03348 and 0.03544; at epoch 50 they are 0.02082 and 0.02127. The mean gap, 0.01342, is about 30 times the spread between the seeds at epoch 50 (0.00045), so the 1 percent rule does not stand. `docs/prereg.md`'s dated section of November 5, 2026 gives the reasons and proposes all 50 epochs for every scientific TopK fit.

## Set (a)

Not needed. With every scientific TopK fit at 50 epochs (the dated section of November 5, 2026), a check on a set (a) model would decide nothing (Monica, PR #40).

## Tests

`tests/test_topk_stopping_script.py` checks the comparison on constructed fits whose answer is known, and runs the script end to end on a small file.
