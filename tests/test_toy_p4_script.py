"""The helpers of scripts/toy/week2_b2/p4.py, whose committed P4 record depends on them."""

import dataclasses
import importlib.util
import json
import math

import pytest

from iuha.config import ROOT, load
from iuha.toy.p4 import CheckSettings
from iuha.toy.settings import ToySettings

SCRIPT = ROOT / "scripts" / "toy" / "week2_b2" / "p4.py"
spec = importlib.util.spec_from_file_location("p4_script", SCRIPT)
p4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p4)

CELLS = [{"sparsity": s, "fpd_mean": f} for s, f in [(0.0, 1.0), (0.5, 1.2), (0.75, 2.0), (0.9, 3.0)]]


@pytest.fixture
def checks():
    return CheckSettings.from_config(load()["toy_checks"])


def test_compare_lists_reference_sparsities_outside_the_grid_without_a_gap(checks):
    reference = {"sparsity": [0.0, 0.5, 0.95], "fpd_std": [1.0, 1.25, 4.0]}
    compared, outside = p4.compare(CELLS, reference, checks)
    assert [row["sparsity"] for row in compared] == [0.0, 0.5]
    assert compared[1]["gap"] == pytest.approx(1.2 / 1.25 - 1)
    assert compared[1]["within_pass_gap"] is True
    assert [row["sparsity"] for row in outside] == [0.95]
    assert "gap" not in outside[0]
    assert "above" in outside[0]["reason"]


def test_a_reference_sparsity_below_the_grid_is_said_to_be_below(checks):
    cells = CELLS[1:]  # the grid starts at S = 0.5
    _, outside = p4.compare(cells, {"sparsity": [0.2], "fpd_std": [1.0]}, checks)
    assert "below" in outside[0]["reason"] and "0.5" in outside[0]["reason"]


def test_range_description_records_its_extent():
    described = p4.describe_range(CELLS, (1, 2, 3), threshold=1.1)
    assert described["sparsities"] == [0.5, 0.75, 0.9]
    assert described["contiguous"] is True and described["count"] == 3
    assert "note" not in described
    assert p4.describe_range(CELLS, (1, 3), threshold=1.1)["contiguous"] is False


@pytest.mark.parametrize("indices, word", [((), "empty"), ((0, 1, 2, 3), "every sparsity")])
def test_an_empty_or_full_range_is_flagged_for_the_mentor(indices, word):
    described = p4.describe_range(CELLS, indices, threshold=1.1)
    assert word in described["note"]
    assert set(described) >= {"threshold", "indices", "sparsities", "count", "contiguous"}  # one shape for all


def standard_grid_file(tmp_path, settings, change_cell=None, change_settings=None):
    cells = [{"sparsity": s, "fpd_mean": 1.0 + s, "restarts": settings.restarts} for s in settings.sparsity_grid()]
    if change_cell:
        cells[3] = {**cells[3], **change_cell}
    recorded = {**dataclasses.asdict(settings), **(change_settings or {})}
    path = tmp_path / "standard_grid.json"
    path.write_text(json.dumps({"settings": recorded, "by_sparsity": cells, "code": {}}))
    return path


@pytest.fixture
def settings():
    return ToySettings.from_config(load()["toy"])


def test_standard_arm_reads_a_matching_file(settings, tmp_path):
    _, cells = p4.standard_arm(settings, standard_grid_file(tmp_path, settings))
    assert len(cells) == len(settings.sparsity_grid())


@pytest.mark.parametrize(
    "change_cell, change_settings",
    [
        ({"fpd_mean": math.nan}, None),
        ({"fpd_mean": -1.0}, None),
        ({"restarts": 9}, None),
        ({"sparsity": 0.123}, None),
        (None, {"steps": 1000}),
    ],
)
def test_standard_arm_refuses_a_file_that_does_not_match(settings, tmp_path, change_cell, change_settings):
    with pytest.raises(SystemExit):
        p4.standard_arm(settings, standard_grid_file(tmp_path, settings, change_cell, change_settings))
