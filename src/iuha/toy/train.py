# Copied from github.com/Brokttv/Robustness-Superposition-causality (code/train.py, commit 26fadfa8),
# under the MIT license below. Team iuha's changes are listed in src/iuha/toy/__init__.py.
#
# MIT License
#
# Copyright (c) 2026 ADAM
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch


def L2_attack(input, model, label, criterion, epsilon_factor, radius_norm, noise_std):
    """One-step L2 attack (Section 3.1.3, Eq. 2): x_adv = x + eps * g / ||g||, with g the gradient of the error at a
    noisy copy of x. radius_norm "own" sets eps to epsilon_factor times each input's own norm; "mean" sets it to
    epsilon_factor times the batch's mean input norm. Only the input's gradient is taken; the model's are left."""
    if radius_norm not in ("own", "mean"):
        raise ValueError(f"radius_norm must be 'own' or 'mean', got {radius_norm!r}")
    noisy = (input + torch.randn_like(input) * noise_std).requires_grad_(True)

    output = model(noisy)
    loss_n = criterion(output, label)
    (grad,) = torch.autograd.grad(loss_n, noisy)

    norm = torch.linalg.norm(input, ord=2, dim=1, keepdim=True)
    epsilon = norm * epsilon_factor if radius_norm == "own" else norm.mean() * epsilon_factor

    # The floor only stops 0 / 0 for an input whose gradient is exactly zero; any nonzero gradient gets a full step.
    grad_norm = torch.linalg.norm(grad, ord=2, dim=1, keepdim=True).clamp(min=torch.finfo(grad.dtype).tiny)
    unit_direction = grad / grad_norm

    perturbation = epsilon * unit_direction
    adversarial = input + perturbation

    return adversarial.detach()


def mixed_loss(model, x, y, attack, criterion, mix):
    """Section 3.1.4, Eq. (3): mix * L(x) + (1 - mix) * L(x_adv)."""
    return mix * criterion(model(x), y) + (1 - mix) * criterion(model(attack), y)


def adv_train(batches, criterion, optimizer, model, device, settings):
    model.train()
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        attack = L2_attack(
            x, model, y, criterion, settings.attack_radius, settings.attack_norm_train, settings.attack_noise
        )
        loss_fn = mixed_loss(model, x, y, attack, criterion, settings.adversarial_mix)

        optimizer.zero_grad()
        loss_fn.backward()
        optimizer.step()


def clean_train(batches, criterion, optimizer, model, device):
    model.train()
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        preds = model(x)
        loss = criterion(preds, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def test(batches, criterion, model, device, settings):
    """Mean clean and attacked reconstruction error over the batches, attacked as Section 3.1.3 measures."""
    model.eval()
    loss_attack = 0.0
    loss_clean = 0.0
    count = 0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        attack = L2_attack(
            x, model, y, criterion, settings.attack_radius, settings.attack_norm_measure, settings.attack_noise
        )

        with torch.inference_mode():
            preds_adv = model(attack)
            loss_attack += criterion(preds_adv, y).item()
            preds_clean = model(x)
            loss_clean += criterion(preds_clean, y).item()
        count += 1

    return loss_clean / count, loss_attack / count
