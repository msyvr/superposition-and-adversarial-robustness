"""Tests for scripts/x3/week9_b2/figure.py: X3's figure reads the committed readings and draws what they say."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("x3_figure", ROOT / "scripts/x3/week9_b2/figure.py")
figure = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(figure)


def _cell(cells, name, measure, condition):
    return next(c for c in cells if (c["input"], c["measure"], c["condition"]) == (name, measure, condition))


def test_cells_are_the_eighteen_primary_readings():
    cells = figure.cells()
    assert len(cells) == 18
    assert {c["input"] for c in cells} == {"double", "tight_frame", "drop"}
    assert {c["measure"] for c in cells} == {"count", "topk"} and {c["condition"] for c in cells} == set(figure.CONDITIONS)
    assert all(len(c["percent"]) == 2 for c in cells)


def test_percent_changes_are_against_x_hat_at_the_same_seed():
    cells = figure.cells()
    doubled = _cell(cells, "double", "count", "raw")
    assert doubled["percent"] == pytest.approx([100 * (45.4243 - 38.1330) / 38.1330, 100 * (47.5735 - 39.0653) / 39.0653],
                                               abs=0.01)
    assert _cell(cells, "double", "count", "rescale")["percent"] == [0.0, 0.0]        # bit-identical inputs
    frame = _cell(cells, "tight_frame", "count", "standardize")
    assert sum(frame["percent"]) / 2 == pytest.approx(25.6, abs=0.1)
    assert sum(_cell(cells, "drop", "topk", "rescale")["percent"]) / 2 == pytest.approx(-17.4, abs=0.1)


def test_readings_and_expectations_come_from_the_committed_report():
    cells = figure.cells()
    not_met = sorted((c["input"], c["measure"], c["condition"]) for c in cells if c["reading"] != "met")
    assert not_met == [("tight_frame", "count", "raw"), ("tight_frame", "count", "rescale"),
                       ("tight_frame", "count", "standardize"), ("tight_frame", "topk", "standardize")]
    assert _cell(cells, "double", "count", "raw")["expected"] == "rises"
    assert _cell(cells, "double", "topk", "raw")["expected"] == "unchanged"
    assert _cell(cells, "drop", "count", "raw")["expected"] == "falls"


def test_expected_band_is_the_region_the_registered_reading_allows():
    assert figure.band("rises", -20, 30) == (0, 30)
    assert figure.band("falls", -20, 30) == (-20, 0)
    assert figure.band("unchanged", -20, 30) == (-5, 5)                 # the registered 5 percent
    with pytest.raises(ValueError):
        figure.band("mixed", -20, 30)


def test_a_reading_that_disagrees_with_the_values_stops_the_figure(tmp_path):
    report = (ROOT / "scripts/x3/week8_b2/x3_readings.json").read_text(encoding="utf-8")
    bad = tmp_path / "x3_readings.json"
    bad.write_text(report.replace('"input": "drop"', '"input": "drop_other"', 1), encoding="utf-8")
    with pytest.raises(SystemExit):
        figure.cells(readings=bad)


def test_the_figure_is_written_and_is_reproducible(tmp_path):
    figure.draw(figure.cells(), tmp_path)
    first = (tmp_path / "x3_readings.pdf").read_bytes()
    assert first.startswith(b"%PDF") and (tmp_path / "x3_readings.png").stat().st_size > 10_000
    assert b"/Type3" not in first                                       # TrueType fonts only
    figure.draw(figure.cells(), tmp_path)
    assert (tmp_path / "x3_readings.pdf").read_bytes() == first
