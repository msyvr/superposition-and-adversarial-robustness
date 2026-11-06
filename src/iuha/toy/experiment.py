# Copied from github.com/Brokttv/Robustness-Superposition-causality (code/main.py, commit 26fadfa8),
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

import time

import torch
from torch import nn

from .data import fresh_batches
from .model import Model
from .train import adv_train, clean_train, test
from .utils import interference, set_seed, superposition

ARMS = ("standard", "adversarial")


def make_optimizer(model, learning_rate):
    """Adam without weight decay, as the task brief (B2) sets; Section 3 does not name the optimizer."""
    return torch.optim.Adam(model.parameters(), lr=learning_rate)


def wait_for(device):
    """GPU work is asynchronous; finish it before reading the clock."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def train_model(arm, sparsity, restart, settings, device):
    """Trains one model for settings.steps steps on fresh inputs, seeded by its restart, so both arms at one restart
    start from the same weights. Returns the model and its training wall time in seconds."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    set_seed(restart)
    model = Model(settings.n_features, settings.n_hidden, settings.init_std).to(device)
    optimizer = make_optimizer(model, settings.learning_rate)
    criterion = nn.MSELoss()
    batches = fresh_batches(sparsity, settings.batch_size, settings.steps, settings.n_features)

    start = time.perf_counter()
    if arm == "standard":
        clean_train(batches, criterion, optimizer, model, device)
    else:
        adv_train(batches, criterion, optimizer, model, device, settings)
    wait_for(device)
    return model, time.perf_counter() - start


def measure(model, sparsity, restart, settings, device):
    """Features per dimension, interference, and clean and attacked error on fresh inputs that training never drew."""
    set_seed(settings.measure_seed_offset + restart)
    batches = fresh_batches(sparsity, settings.batch_size, settings.measure_batches, settings.n_features)
    start = time.perf_counter()
    clean_error, attacked_error = test(batches, nn.MSELoss(), model, device, settings)
    wait_for(device)
    return {
        "fpd": superposition(model),
        "interference": interference(model),
        "clean_error": clean_error,
        "attacked_error": attacked_error,
        "attacked_over_clean": attacked_error / clean_error,
        "measure_seconds": time.perf_counter() - start,
    }


def run(sparsities, restart, settings, device, on_model=None):
    """Trains and measures both arms at each sparsity. A model's vulnerability is its attacked-over-clean error
    divided by the same ratio for the same arm at S = 0, the model with every feature present. Section 3.1.3
    compares against "a model without superposition"; dividing each arm by its own S = 0 model is the task brief's
    reading (B3), so compare arms by attacked_over_clean, not vulnerability. on_model, if given, is called with each
    model's row as it finishes."""
    if 0.0 not in sparsities:
        raise ValueError("vulnerability needs the S = 0 baseline among the sparsities")
    rows = []
    for arm in ARMS:
        for sparsity in sparsities:
            model, train_seconds = train_model(arm, sparsity, restart, settings, device)
            row = {
                "arm": arm,
                "sparsity": sparsity,
                "restart": restart,
                "device": device.type,
                "train_seconds": train_seconds,
                **measure(model, sparsity, restart, settings, device),
            }
            rows.append(row)
            if on_model is not None:
                on_model(row)
    baseline = {r["arm"]: r["attacked_over_clean"] for r in rows if r["sparsity"] == 0.0}
    return [{**r, "vulnerability": r["attacked_over_clean"] / baseline[r["arm"]]} for r in rows]
