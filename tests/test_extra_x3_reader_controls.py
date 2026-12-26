"""Standalone checks for the separate EXTRA X3 scalar replay."""

import runpy
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1] / "scripts/extra/x3_reader_controls"
api = runpy.run_path(str(BASE / "replay.py"))


def test_saved_tables():
    data = api["load"]()
    text = api["report"](data)
    assert text in (BASE / "README.md").read_text(encoding="utf-8")
    assert "|All five|+2.591|+4.488|+4.390|" in text
    assert "|Mean|-51.633|-51.839|+1.198|" in text


def test_denominator_and_reader_order():
    r = {
        "B": 40,
        "F": 30,
        "R": 20,
        "R0": 20,
        "M": 22,
        "P": 18,
        "scale": 2,
        "penalty": 0.05,
        "head": {"MM": 0.3, "MR": 0.1, "RM": 0.2, "RR": 0.4},
    }
    assert api["contrasts"](r) == pytest.approx([25, 5, -5, -10, 20, -20])


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "duplicate",
        "source",
        "penalty",
        "cosine",
        "nan",
        "rotation",
        "transfer",
        "norm",
    ],
)
def test_bad_records(case):
    data = api["load"]()
    rows = data["cifar10"]
    t = data["imagenet"]
    if case == "missing":
        rows.pop()
    elif case == "duplicate":
        rows[1] = rows[0]
    elif case == "source":
        rows[0]["source_sha256"] = rows[2]["source_sha256"]
    elif case == "penalty":
        rows[0]["penalty"] = 0.3
    elif case == "cosine":
        t["cos2"][1] = t["cos2"][0]
    elif case == "nan":
        rows[0]["head"]["RM"] = float("nan")
    elif case == "rotation":
        rows[0]["R0"] += 0.02
    elif case == "transfer":
        t["readers"].pop()
    else:
        t["norms"]["M"] *= 1.1
    with pytest.raises(ValueError):
        api["report"](data)
