"""scripts/set_b/week3_b3_stopping/stopping_check.py on constructed fits, and once end to end on a small file."""

import importlib.util
import json

import pytest
import torch

from iuha.config import ROOT

spec = importlib.util.spec_from_file_location(
    "stopping_check", ROOT / "scripts" / "set_b" / "week3_b3_stopping" / "stopping_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)


def fit(seed, errors, rule_epoch):
    return {"seed": seed, "rule_epoch": rule_epoch,
            "epoch_scores": [{"error": e, "dead_latents": 3} for e in errors]}


def test_a_gap_within_the_seed_spread_keeps_the_rule():
    # seed 1 stops at epoch 3 (0.30), ends at 0.29: gap 0.01. Seed 2 at epoch 2 (0.36), ends at 0.33: gap 0.03.
    # Mean gap 0.02; spread at the end |0.29 - 0.33| = 0.04.
    summary = check.summarize([fit(1, [0.5, 0.4, 0.30, 0.29], 3), fit(2, [0.5, 0.36, 0.34, 0.33], 2)])
    assert summary["mean_gap"] == pytest.approx(0.02)
    assert summary["seed_spread_at_last"] == pytest.approx(0.04)
    assert summary["seed_spread_at_rule"] == pytest.approx(0.06)
    assert summary["rule_stands"]


def test_a_gap_beyond_the_seed_spread_calls_for_a_rule():
    # gaps 0.1 and 0.1, spread at the end 0.01
    summary = check.summarize([fit(1, [0.5, 0.4, 0.3], 2), fit(2, [0.5, 0.41, 0.31], 2)])
    assert summary["mean_gap"] == pytest.approx(0.1)
    assert not summary["rule_stands"] and "proposes a rule" in summary["verdict"]


def test_an_error_that_rises_after_the_rules_epoch_counts_as_a_gap_too():
    # the error rises by 0.1 after the rule's epoch at both seeds: gap -0.1, spread 0.01
    summary = check.summarize([fit(1, [0.5, 0.3, 0.4], 2), fit(2, [0.5, 0.31, 0.41], 2)])
    assert summary["mean_gap"] == pytest.approx(-0.1)
    assert not summary["rule_stands"]


def test_a_rule_that_never_fires_reads_the_last_epoch():
    seed = check.seed_summary(fit(1, [0.5, 0.4, 0.3], None))
    assert seed["error_at_rule"] == seed["error_at_last"] == 0.3 and seed["gap"] == 0.0


def test_the_check_needs_exactly_two_seeds():
    with pytest.raises(ValueError, match="two seeds"):
        check.summarize([fit(1, [0.5], None)])


def test_a_dict_without_a_key_is_refused(tmp_path):
    path = tmp_path / "acts.pt"
    torch.save({"layer4.1": torch.zeros(2, 3, 4)}, path)
    with pytest.raises(ValueError, match="--key"):
        check.load_acts(path, None)
    assert check.load_acts(path, "layer4.1").shape == (2, 3, 4)


def test_the_check_end_to_end_on_a_small_file(tmp_path):
    """A conv-shaped tensor [images, channels, H, W]: 50 epochs at two seeds, every row scored after each."""
    g = torch.Generator().manual_seed(0)
    path, out = tmp_path / "acts.pt", tmp_path / "check.json"
    torch.save(torch.relu(torch.randn(100, 4, 2, 2, generator=g)), path)
    check.main(["--acts", str(path), "--label", "test", "--out", str(out), "--device", "cpu"])
    result = json.loads(out.read_text())
    assert result["inputs"]["rows"] == 400 and result["inputs"]["sha256"] == check.file_sha256(path)
    assert [f["epochs_run"] for f in result["fits"]] == [50, 50]
    assert all(len(f["epoch_scores"]) == 50 for f in result["fits"])
    assert result["condition"]["condition"] == "standardize" and result["k"] == 16
    assert set(result["summary"]) >= {"mean_gap", "seed_spread_at_last", "rule_stands", "verdict"}
