"""Set (a)'s earlier-stage report (scripts/set_a/week5_c3/stage_report.py): descriptive slopes and no within-series
outcome (docs/prereg.md, December 15: no direction is registered there). Layer4 (C6) keeps set_a_measure.py's report
and its outcome. Fabricated records; no Hub, no GPU."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "set_a" / "week3_c6"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sam = _load("set_a_measure_report_test", ROOT / "scripts" / "set_a" / "week3_c6" / "set_a_measure.py")
stage_report = _load("stage_report_test", ROOT / "scripts" / "set_a" / "week5_c3" / "stage_report.py")


class FakeHub:
    def __init__(self, stage, rows):
        self.d = {}
        for i, e in enumerate((0, 1, 3, 5)):
            for p in sam.files_for("resnet50", e, stage, rows):
                stem = Path(p).stem.split("_rows")[0]
                if stem == "stats":
                    self.d[p] = {"clean": {"mean_norm": 4.0 + 0.3 * i}, "top1_accuracy": 76.0 - 5 * i,
                                 "gpu": "NVIDIA A100-SXM4-40GB"}
                elif stem.startswith("count_"):
                    self.d[p] = {"count": 2400.0 - 300 * i + (7 * i if stem == "count_rescale" else 0)}
                else:
                    self.d[p] = {"error": {k: 0.40 - 0.02 * i + 0.01 * j for j, k in enumerate(("8", "16", "32"))}}
        self.files = set(self.d)

    def read_json(self, p):
        return self.d[p]


@pytest.mark.parametrize("stage", ["layer3", "layer2", "layer1"])
def test_earlier_stage_reports_describe_slopes_without_outcomes(stage, tmp_path, capsys):
    a = types.SimpleNamespace(arch="resnet50", stage=stage, topk_rows=490000, out=tmp_path)
    stage_report.report(a, FakeHub(stage, 490000))
    name = f"set_a_resnet50_{stage}_rows490000"
    summary = json.loads((tmp_path / f"{name}.json").read_text(encoding="utf-8"))
    assert summary["reading"].startswith("a description")
    for o in summary["outcomes"].values():
        assert {"r_p", "r_g", "delta", "norm_ratio"} <= set(o)
        assert not {"outcome", "share", "models"} & set(o)
    md = (tmp_path / f"{name}.md").read_text(encoding="utf-8")
    assert "No direction is registered at this stage" in md
    assert "| outcome |" not in md and "(trend)" not in md


def test_layer4_keeps_its_outcome(tmp_path, capsys):
    a = types.SimpleNamespace(arch="resnet50", stage="layer4", topk_rows=None, out=tmp_path, norm="l2")
    sam.report(a, FakeHub("layer4", None))
    summary = json.loads((tmp_path / "set_a_c6_resnet50.json").read_text(encoding="utf-8"))
    assert summary["reading"] == "a trend: four models, one per epsilon"
    assert all("outcome" in o for o in summary["outcomes"].values())
    assert "| outcome |" in (tmp_path / "set_a_c6_resnet50.md").read_text(encoding="utf-8")


def test_stage_report_refuses_layer4(tmp_path):
    a = types.SimpleNamespace(arch="resnet50", stage="layer4", topk_rows=None, out=tmp_path)
    with pytest.raises(ValueError):
        stage_report.report(a, FakeHub("layer4", None))
