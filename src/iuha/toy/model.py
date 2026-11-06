# Copied from github.com/Brokttv/Robustness-Superposition-causality (code/model.py, commit 26fadfa8),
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
import torch.nn.functional as F
from torch import nn


class Model(nn.Module):
    """h = W x and x' = ReLU(W^T h + b) (Section 3.1.1, which prints W^T x for W^T h). W is n_hidden by n_features,
    so feature i's direction is the column w[:, i]."""

    def __init__(self, n_features: int, n_hidden: int, init_std: float):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_hidden, n_features) * init_std)
        self.b = nn.Parameter(torch.zeros(n_features))

    def forward(self, x):
        hidden = x @ self.w.T  # (batch, n_features) -> (batch, n_hidden)
        return F.relu(hidden @ self.w + self.b)  # (batch, n_hidden) -> (batch, n_features)
