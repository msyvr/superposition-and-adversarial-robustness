"""Earlier-stage direction labels are unregistered; preserve all primary results."""
import csv
import importlib.util
import json

import pytest

from iuha import decision
from iuha.config import ROOT

spec = importlib.util.spec_from_file_location("c5_relabel", ROOT / "scripts/set_b/week4_c5/relabel_secondary.py")
relabel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(relabel)
c4 = relabel.c4


@pytest.mark.parametrize("stage", relabel.STAGES)
def test_secondary_replay_never_calls_a_directional_classifier(stage, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("an earlier-stage published direction was never registered")

    monkeypatch.setattr(decision, "activation_outcome", forbidden)
    result = relabel.replay(stage)
    assert result["count_directional_outcome_registered"] is False
    assert result["measures"]["count"]["r_p"]["df"] == 10
    for measure in result["measures"].values():
        assert not {"outcome", "published_sign", "share", "uncovered_reason"} & measure.keys()
    table = "\n".join(c4.table_lines(result["measures"], stage))
    assert "| outcome |" not in table and "share Δ/R_P" not in table
    assert "not yet measured" in table  # partial TopK is not silently called complete


@pytest.mark.parametrize(("folder", "reference"), [
    ("week4_c4", "t4_ref"), ("week4_c4", "ncsa_ref"), ("week4_c4", "ncsa_ref_same_run"),
    ("week5_c5", "t4x5_ref"), ("week5_c5", "ncsax5_ref"),
])
@pytest.mark.parametrize("measure", ("count", "topk"))
def test_all_saved_primary_variants_retain_their_numbers_and_classifications(folder, reference, measure):
    directory = ROOT / "scripts/set_b" / folder
    with (directory / f"c4_values_{reference}.csv").open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if r["measure"] == measure]
    expected = json.loads((directory / f"c4_primary_{reference}.json").read_text(encoding="utf-8"))["measures"][measure]
    got = c4.effect_summary([float(r["p_value"]) for r in rows], [float(r["g_value"]) for r in rows],
                            [float(r["epsilon"]) for r in rows], 1 if measure == "count" else -1,
                            [float(r["clean_mean_norm"]) for r in rows], "layer4.1")
    assert got["outcome"] == expected["outcome"]
    assert got["models"] == expected["models"]
    for key in ("r_p", "r_g", "delta"):
        assert got[key] == pytest.approx(expected[key], rel=1e-12, abs=1e-12)
    assert got["norm_ratio"] == pytest.approx(expected["norm_ratio"], rel=1e-12)
    if expected["share"] is None:
        assert got["share"] is None
    else:
        assert got["share"] == pytest.approx(expected["share"], rel=1e-12)
    row = {"measure": measure, "status": "computed", "p_condition": expected["p_condition"],
           "g_condition": expected["g_condition"], **got}
    assert "| outcome |" in "\n".join(c4.table_lines({measure: row}, "layer4.1"))


def test_secondary_replay_rejects_a_changed_interval(monkeypatch):
    original = c4.effect_summary

    def changed(*args):
        result = original(*args)
        result["r_p"]["estimate"] += 1e-6
        return result

    monkeypatch.setattr(c4, "effect_summary", changed)
    with pytest.raises(AssertionError):
        relabel.replay("relu")


def test_earlier_topk_classification_and_mixed_table_remain_available():
    p, g = [1, 1.1, 0.9, 1.4, 1.5, 1.3], [1, 0.95, 1.05, 1.2, 1.1, 1.3]
    eps, norms = [0, 0, 0, 0.03, 0.03, 0.03], [1.0] * 6
    expected = c4.effect_summary(p, g, eps, -1, norms, "layer4.1", "topk")
    got = c4.effect_summary(p, g, eps, -1, norms, "layer1.1", "topk")
    assert got == expected
    count = c4.effect_summary(p, g, eps, None, norms, "layer1.1", "count")
    rows = {key: {"measure": key, "status": "computed", "p_condition": "raw" if key == "count" else "standardize",
                  "g_condition": "rescale", **body} for key, body in (("count", count), ("topk", got))}
    table = "\n".join(c4.table_lines(rows, "layer1.1"))
    assert "not registered for this count stage" in table
    assert f"**{expected['outcome']}**" in table
