"""Readouts of a trained toy model that need only the model itself (the proposal's Toy sweep; week 2, task B1).

Written by team iuha, not copied. FPD and the squared-dot interference are utils.superposition and
utils.interference, so each measure has one definition. Vulnerability is not here: it is read in week 3 (B4),
beside the other arms, once the preregistration is committed.
"""

import math

import torch

from .data import fresh_batches
from .utils import interference, set_seed, superposition


def column_norms(model):
    """||w_i|| for each feature i, its column of W."""
    return torch.linalg.vector_norm(model.w.detach().double(), dim=0)


def stored_count(model, min_norm):
    """The number of columns with norm at least min_norm: the features the model stores (the proposal's terms)."""
    return int((column_norms(model) >= min_norm).sum())


def fixed_energy_interference(model):
    """The squared-dot interference divided by the square of the mean squared column norm. Multiplying W by c
    multiplies both by c^4, so the ratio responds to the arrangement of the columns alone."""
    mean_squared_norm = (column_norms(model) ** 2).mean().item()
    return interference(model) / mean_squared_norm**2


def worst_case_cosine(model):
    """M_i = G_ii / sqrt(sum_j G_ij^2) for each feature, with G = W^T W (Section 14 of Indranil's write-up): the
    cosine between row i of G and the i-th axis, 1 when w_i overlaps no other column. Scale-free, since G_ii and
    the row's norm both scale by c^2. NaN for an all-zero column, whose row of G is zero."""
    w = model.w.detach().double()
    gram = w.T @ w
    return torch.diagonal(gram) / torch.linalg.vector_norm(gram, dim=1)


def stored_worst_case_cosine(model, min_norm):
    """The mean of M_i over stored features (week 3, A2's summary). Every column, stored or not, enters each M_i's
    denominator. NaN when no feature is stored."""
    stored = column_norms(model) >= min_norm
    return worst_case_cosine(model)[stored].mean().item() if stored.any() else math.nan


def code_statistics(model, sparsity, restart, settings, device):
    """The hidden code h = W x on clean inputs at the model's sparsity: its mean norm, and each hidden unit's
    standard deviation (n - 1 denominator). The inputs are settings.measure_batches batches drawn from the
    measuring seed, measure_seed_offset + restart, with nothing else drawn between batches, so every model at one
    sparsity and restart is read on the same inputs."""
    set_seed(settings.measure_seed_offset + restart)
    batches = fresh_batches(sparsity, settings.batch_size, settings.measure_batches, settings.n_features)
    with torch.inference_mode():
        code = torch.cat([x.to(device) @ model.w.T for x, _ in batches]).double().cpu()
    return {
        "code_mean_norm": torch.linalg.vector_norm(code, dim=1).mean().item(),
        "code_unit_std": code.std(dim=0).tolist(),
    }


def readouts(model, sparsity, restart, settings, device):
    """Every readout task B1 records: the stored count, FPD, squared-dot and fixed-energy interference, the mean
    worst-case cosine over stored features, and the hidden code's mean norm and per-unit standard deviations."""
    return {
        "stored_count": stored_count(model, settings.stored_norm),
        "fpd": superposition(model),
        "interference": interference(model),
        "fixed_energy_interference": fixed_energy_interference(model),
        "worst_case_cosine_stored_mean": stored_worst_case_cosine(model, settings.stored_norm),
        **code_statistics(model, sparsity, restart, settings, device),
    }
