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
 
 
def L2_attack(input, model, label, criterion, epsilon_factor=0.1):
    input = input.clone()
    noise = torch.randn_like(input) * 1e-4
    input = input + noise
    input.requires_grad_(True)
 
    output = model(input)
    loss_n = criterion(output, label)
    loss_n.backward()
 
    norm = torch.linalg.norm(input, ord=2, dim=1)
    avrg_norm = norm.mean()
    epsilon = avrg_norm * epsilon_factor
 
    grad = input.grad
    grad_norm = torch.linalg.norm(grad, ord=2, dim=1, keepdim=True).clamp(min=1e-8)
    unit_direction = grad / grad_norm
 
    perturbation = epsilon * unit_direction
    adversarial = input + perturbation
 
    return adversarial.detach()
 
 
def adv_train(dataloader, criterion, optimizer, model, device):
    model.train()
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        attack = L2_attack(x, model, y, criterion, epsilon_factor=0.1)
        preds_adv = model(attack)
        preds_clean = model(x)
        loss_adv = criterion(preds_adv, y)
        loss_clean = criterion(preds_clean, y)
        loss_fn = 0.5 * loss_adv + 0.5 * loss_clean
 
        optimizer.zero_grad()
        loss_fn.backward()
        optimizer.step()
 
 
def clean_train(dataloader, criterion, optimizer, model, device):
    model.train()
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        preds = model(x)
        loss = criterion(preds, y)
 
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
 
 
def test(dataloader, criterion, model, device):
    model.eval()
    loss_attack = 0.0
    loss_clean = 0.0
    for x, y in dataloader:
        x, y = x.to(device), y.to(device)
        attack = L2_attack(x, model, y, criterion, epsilon_factor=0.1)
 
        with torch.inference_mode():
            preds_adv = model(attack)
            loss_attack += criterion(preds_adv, y).item()
            preds_clean = model(x)
            loss_clean += criterion(preds_clean, y).item()
 
    avg_loss_adv = loss_attack / len(dataloader)
    avg_loss_clean = loss_clean / len(dataloader)
    local_vuln = avg_loss_adv / avg_loss_clean
 
    return local_vuln
