"""Check the diagnostic export without training readers."""

import hashlib
import json
import runpy
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1] / "scripts/extra/x3_reader_controls"
api = runpy.run_path(str(BASE / "diagnostics.py"))


def saved():
    return json.loads((BASE / "diagnostics.json").read_bytes())


def test_public_scalar_replay():
    data = api["inputs"]()
    b = (BASE / "diagnostics.json").read_bytes().replace(b"\r\n", b"\n")
    assert api["digest"](b) == api["PIN"]
    summary = api["summarize"](data, saved())
    assert summary in (BASE / "README.md").read_text(encoding="utf8")
    assert "27/30" in summary
    assert api["pair_table"](data) == (BASE / "paired_changes.csv").read_text()
    assert len(api["pair_table"](data).splitlines()) == 31


@pytest.mark.parametrize(
    "mutation",
    ["source", "rotation", "scaling", "pair", "share", "split", "ranking", "count"],
)
def test_bad_scalar_rejected(mutation):
    d = saved()
    s = d["sources"][-1]
    r = d["pairs"][0]
    if mutation == "source":
        d["sources"].pop()
    elif mutation == "rotation":
        s["equivariance_ratio"] = 1.001
    elif mutation == "scaling":
        s["F"]["norm"] *= 1.01
    elif mutation == "pair":
        d["pairs"][-1] = r
    elif mutation == "share":
        r["cells"]["MR"]["head"] += 0.02
    elif mutation == "split":
        r["cells"]["MB"]["amplitude"] += 0.01
    elif mutation == "ranking":
        r["replaced"]["R"] = 6
    else:
        r["cells"]["RR"]["count"] += 1
    with pytest.raises(ValueError):
        api["check"](api["inputs"](), d)


def test_comparison_fixture_demonstrates_detection_only():
    # These are fixtures for the comparator. No new reader fit is performed.
    compare = runpy.run_path(str(BASE / "compare_reader.py"))["compare"]
    ref = api["inputs"]()
    fixture = {
        "readers": [
            r
            for r in api["inputs"]()["cifar10"]
            if (r["network"], r["source"]) == (1, 1003)
        ]
    }
    assert len(compare(fixture, ref)) == 18
    fixture["readers"][0]["F"] += 0.001
    fixture["readers"][1]["head"]["MR"] += 0.002
    assert [r["field"] for r in compare(fixture, ref) if not r["within_tolerance"]] == [
        "F",
        "MR",
    ]
    fixture["readers"].pop()
    with pytest.raises(ValueError):
        compare(fixture, ref)


def test_gpu_check_matches_saved_counts_shares_and_implementation():
    packet = json.loads((BASE / "gpu_check.json").read_bytes())
    assert (packet["job"], packet["network"], packet["source"]) == (13431880, 1, 1003)
    for path, digest in packet["sha256_lf"].items():
        raw = (BASE.parents[2] / path).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(raw).hexdigest() == digest
    check = packet["comparison"]
    raw = (json.dumps(check, indent=2) + "\n").encode()
    assert hashlib.sha256(raw).hexdigest() == packet["comparison_sha256"]
    assert check["exact"] == len(check["rows"]) == 18 and check["within_tolerance"]
    measured = []
    readme = (BASE / "README.md").read_text(encoding="utf-8")
    for seed in (1001, 1002):
        cells = {r["field"]: r["rerun"] for r in check["rows"] if r["reader"] == seed}
        assert set(cells) == {"B", "F", "R", "M", "P", "MM", "MR", "RM", "RR"}
        assert (
            f"| {seed} | " + " | ".join(f"{v:.6f}" for v in cells.values()) + " |"
            in readme
        )
        measured.append({"reader": seed, "head": cells, **cells})
    compare = runpy.run_path(str(BASE / "compare_reader.py"))["compare"]
    assert compare({"readers": measured}, api["inputs"]()) == check["rows"]
    assert all(row["exact"] and row["absolute_error"] == 0 for row in check["rows"])
