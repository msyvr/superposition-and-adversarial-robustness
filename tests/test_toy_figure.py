"""scripts/toy/week9_b3/figure.py: the toy's figure for the paper (week 9 B3)."""

import importlib.util
import json
import shutil
import statistics

import pytest

from iuha.config import ROOT

spec = importlib.util.spec_from_file_location("toy_figure", ROOT / "scripts/toy/week9_b3/figure.py")
figure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figure)


@pytest.fixture(scope="module")
def data():
    return figure.load()


def test_every_arm_has_thirty_sparsities_of_ten_restarts(data):
    assert tuple(data["rows"]) == ("standard", "adversarial", "penalty")
    for rows in data["rows"].values():
        assert len(rows) == 300
        assert sorted({r["sparsity_index"] for r in rows}) == list(range(30))


def test_series_are_the_restarts_means_and_standard_deviations(data):
    series = figure.series(data, "fpd")
    rows = [r["fpd"] for r in data["rows"]["penalty"] if r["sparsity_index"] == 17]
    assert len(rows) == 10
    assert series["penalty"]["mean"][17] == pytest.approx(statistics.fmean(rows), rel=1e-12)
    assert series["penalty"]["sd"][17] == pytest.approx(statistics.stdev(rows), rel=1e-12)
    assert len(series["standard"]["sparsity"]) == 30
    assert series["standard"]["sparsity"][0] == 0.0 and series["standard"]["sparsity"][-1] == pytest.approx(0.9)


def test_vulnerability_is_one_at_sparsity_zero_in_every_arm(data):
    series = figure.series(data, "vulnerability")
    for arm in figure.ARMS:
        assert series[arm]["mean"][0] == pytest.approx(1.0)
        assert series[arm]["sd"][0] == pytest.approx(0.0, abs=1e-12)


def test_the_shaded_span_is_the_superposition_range(data):
    low, high = figure.superposition_span(data)
    assert low == pytest.approx(0.27210461560168486)
    assert high == pytest.approx(0.9)
    assert data["excluded"] == []


def test_a_summary_that_disagrees_with_the_models_stops_the_figure(tmp_path):
    for arm in figure.ARMS:
        shutil.copy(figure.READOUTS / f"readouts_{arm}.json", tmp_path)
    path = tmp_path / "readouts_adversarial.json"
    changed = json.loads(path.read_text(encoding="utf-8"))
    changed["by_sparsity"][12]["fpd_mean"] += 0.01
    path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(SystemExit, match="adversarial"):
        figure.series(figure.load(readouts=tmp_path), "fpd")


def test_the_figure_is_written_with_truetype_fonts_and_is_reproducible(data, tmp_path):
    figure.draw(data, tmp_path)
    first = (tmp_path / "toy_readouts.pdf").read_bytes()
    assert first.startswith(b"%PDF") and b"/Type3" not in first
    assert (tmp_path / "toy_readouts.png").stat().st_size > 10_000
    figure.draw(data, tmp_path)
    assert (tmp_path / "toy_readouts.pdf").read_bytes() == first
