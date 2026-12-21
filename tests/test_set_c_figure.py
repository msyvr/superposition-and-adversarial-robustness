"""scripts/set_c/week9_b3/figure.py: set (c)'s figure for the paper (week 9 B3)."""

import importlib.util
import json
import statistics

import pytest

from iuha.config import ROOT

spec = importlib.util.spec_from_file_location("set_c_figure", ROOT / "scripts/set_c/week9_b3/figure.py")
figure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figure)


@pytest.fixture(scope="module")
def cells():
    return figure.cells()


def test_cells_are_the_eight_measure_and_condition_pairs(cells):
    assert [(c["measure"], c["condition"]) for c in cells] == [
        ("count", "raw"), ("count", "rescale"), ("count", "standardize"),
        ("comparison", "raw"), ("comparison", "rescale"), ("comparison", "standardize"),
        ("topk_k16", "standardize"), ("topk_k16", "rescale")]
    assert all(len(c["robust"]) == 3 and len(c["non_robust"]) == 3 for c in cells)


def test_each_value_is_over_the_non_robust_groups_mean(cells):
    for cell in cells:
        assert statistics.fmean(cell["non_robust"]) == pytest.approx(1.0, rel=1e-12)
        assert cell["ratio"] == pytest.approx(statistics.fmean(cell["robust"]), rel=1e-12)
    count_raw = cells[0]
    assert count_raw["ratio"] == pytest.approx(63.13261742216889 / 25.095269864843743, rel=1e-12)
    assert count_raw["robust"][0] == pytest.approx(67.29754443675054 / 25.095269864843743, rel=1e-12)


def test_the_robust_data_models_are_higher_in_every_cell(cells):
    assert all(min(c["robust"]) > max(c["non_robust"]) for c in cells)
    assert [round(c["ratio"], 1) for c in cells] == [2.5, 2.7, 3.3, 3.0, 3.0, 3.1, 3.2, 2.8]


def test_a_table_that_disagrees_with_the_values_stops_the_figure(tmp_path):
    changed = json.loads(figure.OUTCOMES.read_text(encoding="utf-8"))
    changed["table"][0]["robust_mean"] += 0.5
    bad = tmp_path / "set_c_outcomes.json"
    bad.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(SystemExit, match="count, raw"):
        figure.cells(outcomes=bad)


def test_the_figure_is_written_with_truetype_fonts_and_is_reproducible(cells, tmp_path):
    figure.draw(cells, tmp_path)
    first = (tmp_path / "set_c.pdf").read_bytes()
    assert first.startswith(b"%PDF") and b"/Type3" not in first
    assert (tmp_path / "set_c.png").stat().st_size > 10_000
    figure.draw(cells, tmp_path)
    assert (tmp_path / "set_c.pdf").read_bytes() == first
