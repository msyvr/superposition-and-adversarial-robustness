"""The toy model of Gorton and Lewis (2025), Section 3, from Brokttv's reproduction.

data.py, model.py, train.py, utils.py, and experiment.py (Brokttv's main.py) are copied from
github.com/Brokttv/Robustness-Superposition-causality (code/, commit 26fadfa8, MIT license); each keeps the
license notice at its top. The fpernice-google/superposition-adversarial-toy reproduction has no license, so its
code is read and never copied. Settings come from the [toy] section of config.toml, through settings.py.

Every place Brokttv's code differed from Section 3, and the change made. The first four were known (task B2):

1. Amplitudes (data.create_data). Brokttv drew one number per feature for both presence and amplitude, so a
   present feature's amplitude was uniform on (S, 1]. Presence and amplitude are now separate draws, the
   amplitude uniform on [0, 1]. Section 3.1.1 defines only S, the probability that a feature is zero; the
   amplitude follows Elhage et al. (2022), whose setup Section 3.1.1 says it simplifies.
2. Features per dimension (utils.superposition). Brokttv divided ||W||_F^2 by 100, the number of features, as
   Section 3.1.2's Eq. (1) prints it (over n). It now divides by the hidden width, 20: feature i's direction is
   the column w[:, i], and with 100 in the denominator the ratio cannot pass the 1 that the paper's next sentence
   reads as superposition.
3. Optimizer (experiment.make_optimizer). AdamW, whose default weight decay is 0.01, is now Adam without weight
   decay. Section 3 names no optimizer, and Elhage et al.'s code uses AdamW at its default, so this change
   follows the task brief rather than a sentence of the paper.
4. Inputs (data.fresh_batches, train). Brokttv trained on a fixed set of 5,000 inputs, shuffled for 1,901 epochs.
   Training now draws a fresh batch every step; Section 3.1.4 counts training in steps, and nothing in
   Section 3.1 fixes a training set.

Found in reading the code against Section 3:

5. Radius of the training attack (train.L2_attack). Brokttv used 10% of the batch's mean input norm both in
   training and in measuring. Section 3.1.4 trains with "ϵ = 0.1∥x∥2", each input's own norm; Section 3.1.3
   measures with "10% of the average input norm". Each is now used where the paper states it.
6. Where the attack starts. Brokttv stepped from the noisy copy of x and sized the step by the noisy copy's
   norm. Eq. (2) steps from x, so x_adv = x + ϵ·g/||g||, with the gradient g still taken at the noisy copy.
7. Attack gradients. Brokttv's attack called backward(), which wrote gradients into the model's weights; they
   were cleared before each training step, so training was unaffected. torch.autograd.grad now takes only the
   input's gradient. Brokttv floored each input's gradient norm at 1e-8, but the batch-mean loss scales each
   input's gradient by 1/(batch size × 100), so a small but nonzero gradient could get a step shorter than ϵ;
   the floor is now the smallest positive float, which only stops 0 / 0.
8. Mixture (train.mixed_loss). Brokttv hard-coded 0.5·L(x_adv) + 0.5·L(x); it is now Eq. (3),
   α·L(x) + (1 − α)·L(x_adv), with α = adversarial_mix = 0.5 from the config. The value is unchanged.
9. Sparsity grid (settings.sparsity_grid). Brokttv's S = 0, 0.5, 0.7, 0.8, 0.85, 0.9, 0.92, 0.95, 0.98 is now
   Section 3.2's 30 densities log-spaced from 1.0 to 0.1, so S runs from 0 to 0.9.
10. Steps and batch size. 1,901 epochs of 79 batches of 64 (150,179 steps) are now 150,000 steps of 1,024.
    Section 3 does not state the toy batch size; 1,024 is the default of Elhage et al.'s code.
11. Hard-coded values (the learning rate, 100 and 20, the initialization's 0.01, the attack's 0.1 and noise,
    the mixture's 0.5, the sparsities, steps, and batch size) now come from config.toml.
12. Measurement (experiment.measure). Brokttv measured on a fixed set of 2,000 inputs in batches of 64 (the last
    batch, of 16, averaged as if it were full), so the measuring attack's "average input norm" was a mean over
    64 inputs, and it computed vulnerability only for the standard arm (its experiment 3.2). Each model is now
    measured on 100 fresh batches of 1,024 from a seed apart from training, and run() reports features per
    dimension, interference, and vulnerability for both arms.
13. Seeding. Brokttv seeded once per run, so a model's starting weights depended on the models trained before
    it. Each model is now seeded by its restart, so it can be retrained alone, and both arms at one restart
    start from the same weights.
14. Structure. Brokttv's Model(n=20, m=100) used n for the hidden width, the reverse of the paper's n = 100
    features; it is now Model(n_features, n_hidden). main.py is renamed experiment.py, its run_experiment_32
    and run_experiment_33 are replaced by run(), and its command line moves to
    scripts/toy/week1_b3/toy_dry_run.py, whose default device is the CPU (Brokttv's chose CUDA when present; the
    CPU is fastest for this model). Imports are package-relative and sorted by `ruff check --fix`.

Kept from Brokttv, because Section 3 does not set them:

- The initialization: W normal with standard deviation 0.01 (now init_std in the config), b zero.
- The attack's noise: Gaussian, standard deviation 1e-4. The paper says "a small amount of noise".
- The loss: nn.MSELoss, averaged over inputs and features. Section 3.1.1: "The loss is mean squared error."
- The attack's target. Both the attack and adversarial training score the reconstruction of x_adv against the
  clean x. Eq. (2)'s L(x + ϵδ) could also be read as error against x + ϵδ itself, which changes the gradient;
  error against the clean input is the reading of both reproductions and of the paper's "reconstruction error".
- No clipping: x_adv may leave [0, 1]^100, as Eq. (2) has no projection back.
- Vulnerability is a ratio of mean errors over the measured inputs, not a mean of per-input ratios.
"""
