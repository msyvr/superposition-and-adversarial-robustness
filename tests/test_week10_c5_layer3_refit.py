"""Recompute #110 and reject mixed or damaged reader histories. No GPU required."""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "scripts/set_b/week10_c5_layer3_refit"
SPEC = importlib.util.spec_from_file_location("refit_replay", FOLDER / "replay.py")
r = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(r)


def test_complete():
    got = r.replay()
    assert got == json.loads((FOLDER / "summary.json").read_bytes())
    assert [(q["stage"], q["condition"]) for q in got["decisions"] if q["trigger"]] == [
        ("layer3.1", "standardize")
    ]
    assert len(got["records"]) == got["exact_replays"] == 24
    assert [round(x["relative_pct"], 2) for x in got["endpoints"]] == [
        32.33,
        32.33,
        30.32,
        32.07,
        32.07,
        29.86,
    ]
    assert all(x["min_high_minus_max_zero"] > 0 for x in got["endpoints"])


@pytest.mark.parametrize(
    "case",
    [
        "score",
        "seed",
        "checkpoint",
        "tf32",
        "history",
        "dead",
        "condition",
        "scale",
        "version",
        "norm",
    ],
)
def test_mixed(case):
    path = next((FOLDER / "records").glob("*rescale*.json"))
    rec = json.loads(path.read_bytes())
    h = rec["fit"]
    meta = rec["identity"]
    if case == "score":
        h["error_at"]["150"] += 0.01
    if case == "seed":
        h["seed"] = 0
    if case == "checkpoint":
        meta["model_sha256"] = "0" * 64
    if case == "tf32":
        meta["platform"]["tf32"] = True
    if case == "history":
        h["epoch_losses"].pop()
    if case == "dead":
        h["epoch_dead_latents"][0] = -1
    if case == "condition":
        h["condition"] = "raw"
    if case == "scale":
        h["transform"]["scale"] = 1.234
    if case == "version":
        h["topk_version"] = "other"
    if case == "norm":
        h["transform"]["mean_activation_norm"] = float("nan")
    with pytest.raises(ValueError):
        r.validate(
            rec,
            path.name,
            *(
                json.loads((FOLDER / n).read_bytes())
                for n in ("layer3_plan.json", "refit_pins.json", "checkpoint110.json")
            ),
        )


@pytest.mark.parametrize("case", ["duplicate", "missing", "old", "nonfinite"])
def test_coverage(case):
    old = r.original()[1]
    rows = copy.deepcopy(json.loads((FOLDER / "summary.json").read_bytes())["records"])
    if case == "duplicate":
        rows[-1] = rows[0]
    if case == "missing":
        rows.pop()
    if case == "old":
        rows[0]["original50"] += 0.1
    if case == "nonfinite":
        rows[0]["repeat150"] = float("inf")
    with pytest.raises(ValueError):
        r.compare(old, rows)
