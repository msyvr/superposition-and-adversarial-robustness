# Copied from github.com/Brokttv/Robustness-Superposition-causality (code/utils.py, commit 26fadfa8),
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

import random

import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def superposition(model):
    """Features per dimension, ||W||_F^2 / n_hidden (Elhage et al. 2022). Section 3.1.2's Eq. (1) prints the
    denominator as n, the 100 features, but then the ratio cannot pass the 1 that the next sentence reads as
    superposition; dividing by the hidden width is the definition it describes."""
    return (model.w**2).sum().item() / model.w.shape[0]


def interference(model):
    """Mean of (w_i . w_j)^2 over feature pairs i != j, with w_i = w[:, i] (Section 3.3.2's edge weights)."""
    with torch.no_grad():
        gram = model.w.T @ model.w
        distinct = ~torch.eye(gram.shape[0], dtype=torch.bool, device=gram.device)
        return (gram[distinct] ** 2).mean().item()
