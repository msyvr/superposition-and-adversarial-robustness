# Copied from github.com/Brokttv/Robustness-Superposition-causality (code/data.py, commit 26fadfa8),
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


def create_data(sparsity: float, num_samples: int, n_features: int):
    """Each feature is zero with probability S (Section 3.1.1); otherwise its amplitude is uniform on [0, 1], drawn
    independently of whether it is present, as in Elhage et al. (2022), whose setup Section 3.1.1 simplifies. The
    target is the input itself."""
    amplitudes = torch.rand(num_samples, n_features)
    present = torch.rand(num_samples, n_features) > sparsity
    input_data = amplitudes * present.float()
    target = input_data.clone()
    return input_data, target


def fresh_batches(sparsity: float, batch_size: int, steps: int, n_features: int):
    """One new batch per step: training never revisits an input."""
    for _ in range(steps):
        yield create_data(sparsity, batch_size, n_features)
