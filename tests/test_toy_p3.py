"""P3's pieces (week 2, task B3): the settings, the hidden codes, the count fits, and the Spearman outcome."""

import math

import pytest
import torch
from scipy import stats

from iuha.config import load
from iuha.measures.count import CONDITIONS, AEConfig
from iuha.toy.data import fresh_batches
from iuha.toy.model import Model
from iuha.toy.p3 import (
    FAIL,
    PASS,
    P3Settings,
    condition_means,
    count_fits,
    hidden_codes,
    p3_outcome,
)
from iuha.toy.settings import ToySettings
from iuha.toy.utils import set_seed

CONFIG = {"count_codes": 10000, "count_dictionary_size": 200, "count_seeds": [1001, 1002], "p3_spearman": 0.9}
QUICK = AEConfig(max_epochs=2, n_fit_rows=64)  # the contract's autoencoder, cut short so a test takes a second


@pytest.fixture
def settings():
    return ToySettings.from_config(load()["toy"])


@pytest.fixture
def model(settings):
    torch.manual_seed(0)
    return Model(settings.n_features, settings.n_hidden, init_std=0.3)


def test_settings_read_the_config():
    p3 = P3Settings.from_config(load()["toy_p3"])
    assert p3.count_dictionary_size == 200
    assert p3.count_seeds == (1001, 1002)
    assert p3.p3_spearman == 0.9


@pytest.mark.parametrize("change", [{"extra": 1}, {"count_codes": None}])
def test_settings_refuse_a_missing_or_extra_key(change):
    section = {k: v for k, v in {**CONFIG, **change}.items() if v is not None}
    with pytest.raises(ValueError, match="toy_p3"):
        P3Settings.from_config(section)


@pytest.mark.parametrize(
    "change",
    [{"count_codes": 0}, {"count_dictionary_size": -1}, {"count_seeds": []}, {"count_seeds": [7, 7]},
     {"p3_spearman": 0.0}, {"p3_spearman": 1.5}],
)
def test_settings_refuse_out_of_range_values(change):
    with pytest.raises(ValueError, match="toy_p3"):
        P3Settings.from_config({**CONFIG, **change})


def test_hidden_codes_are_the_first_of_b1s_measuring_inputs(model, settings):
    """B3 reads the same inputs B1's code statistics read: the measuring seed's batches, in order."""
    sparsity, restart, n = 0.5, 3, 2500
    set_seed(settings.measure_seed_offset + restart)
    inputs = torch.cat([x for x, _ in fresh_batches(sparsity, settings.batch_size, 3, settings.n_features)])
    with torch.no_grad():
        expected = inputs[:n] @ model.w.T
    codes = hidden_codes(model, sparsity, restart, settings, n)
    assert codes.shape == (n, settings.n_hidden)
    assert torch.equal(codes, expected)


def test_hidden_codes_do_not_depend_on_what_was_drawn_before(model, settings):
    first = hidden_codes(model, 0.9, 1, settings, 100)
    torch.rand(1000)
    assert torch.equal(hidden_codes(model, 0.9, 1, settings, 100), first)


def test_count_fits_cover_every_condition_at_every_seed(model, settings):
    p3 = P3Settings.from_config({**CONFIG, "count_dictionary_size": 16})
    codes = hidden_codes(model, 0.5, 1, settings, 200)
    fits = count_fits(codes, reference_norm=2.0, p3=p3, cfg=QUICK)
    assert [(f["condition"], f["seed"]) for f in fits] == [(c, s) for c in CONDITIONS for s in p3.count_seeds]
    assert all(math.isfinite(f["count"]) and 1 <= f["count"] <= 16 for f in fits)


def test_the_global_rescale_scales_codes_to_the_reference_norm(model, settings):
    p3 = P3Settings.from_config({**CONFIG, "count_dictionary_size": 16, "count_seeds": [5]})
    codes = hidden_codes(model, 0.5, 1, settings, 200)
    own = torch.linalg.vector_norm(codes.double(), dim=1).mean().item()
    (rescaled,) = [f for f in count_fits(codes, 2.0, p3, QUICK) if f["condition"] == "rescale"]
    assert rescaled["mean_activation_norm"] == pytest.approx(own)
    assert rescaled["scale"] == pytest.approx(2.0 / own)


def test_condition_means_average_over_seeds():
    fits = [{"condition": c, "seed": s, "count": float(10 * i + s)} for i, c in enumerate(CONDITIONS) for s in (1, 2)]
    assert condition_means(fits) == {"raw": 1.5, "rescale": 11.5, "standardize": 21.5}


def test_p3_passes_when_the_count_ranks_models_as_the_stored_count_does():
    rho, outcome = p3_outcome([1.0, 2.0, 3.0, 4.0], [10, 20, 30, 40], threshold=0.9)
    assert rho == pytest.approx(1.0)
    assert outcome == PASS


def test_p3_fails_below_the_threshold():
    rho, outcome = p3_outcome([4.0, 3.0, 2.0, 1.0], [10, 20, 30, 40], threshold=0.9)
    assert rho == pytest.approx(-1.0)
    assert outcome == FAIL


def test_p3_counts_a_correlation_at_the_threshold_as_a_pass():
    """'At least 0.9': the threshold itself passes."""
    raw, stored = [1.0, 2.0, 3.0, 4.0, 5.0], [1, 2, 3, 5, 4]
    rho = stats.spearmanr(raw, stored).statistic
    assert p3_outcome(raw, stored, threshold=rho) == (pytest.approx(rho), PASS)


def test_p3_ranks_tied_stored_counts_as_scipy_does():
    raw, stored = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [20, 20, 40, 40, 98, 98]
    rho, _ = p3_outcome(raw, stored, threshold=0.9)
    assert rho == pytest.approx(stats.spearmanr(raw, stored).statistic)


@pytest.mark.parametrize(
    "raw, stored",
    [([1.0, math.nan, 3.0], [1, 2, 3]), ([1.0, 2.0], [1, 2, 3]), ([1.0, 2.0], [1, 2]), ([1.0, 2.0, 3.0], [5, 5, 5])],
)
def test_p3_refuses_input_it_cannot_judge(raw, stored):
    """A count that is not finite, unequal lengths, fewer than three models, or a constant stored count."""
    with pytest.raises(ValueError):
        p3_outcome(raw, stored, threshold=0.9)
