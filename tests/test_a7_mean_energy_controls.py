"""Portable input-integrity and aggregation checks for the offline diagnostic."""
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "scripts/exact/week5_a5/a7_controls"
SPEC = importlib.util.spec_from_file_location("a7_share_replay", PACKAGE / "replay.py")
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


def test_saved_input_integrity_survives_crlf_and_detects_tampering(tmp_path):
    manifest = replay.load(PACKAGE / "manifest.json")
    for row in manifest["records"]:
        source = PACKAGE / row["file"]
        assert replay.text_digest(source) == row["normalized_lf_sha256"]
    example = PACKAGE / manifest["records"][0]["file"]
    target = tmp_path / "converted.json"
    target.write_bytes(example.read_text(encoding="utf-8").replace("\n", "\r\n").encode())
    assert replay.text_digest(target) == replay.text_digest(example)
    data = replay.load(target)
    data["clean"]["per_channel_mean"][0] += 0.001
    target.write_text(json.dumps(data), encoding="utf-8")
    assert replay.text_digest(target) != replay.text_digest(example)


def test_energy_guard_and_mean_of_slot_fractions():
    clean = {"per_channel_mean": [1.0], "per_channel_std": [0.0]}
    adv = {"per_channel_mean": [0.0], "per_channel_std": [2.0]}
    # Equal slot weighting gives 1/2; pooling energy instead would give 1/5.
    assert replay.model_shares({"clean": clean, "adversarial": adv})["mean"] == 0.5
    assert replay.model_shares({"clean": clean, "adversarial": None})["mean"] == 1
    for value in (0.0, math.inf, math.nan):
        with pytest.raises(ValueError):
            replay.share({"per_channel_mean": [value], "per_channel_std": [0.0]})


def test_offline_cli_replays_published_group_table_from_another_directory(tmp_path):
    output = tmp_path / "replay"
    subprocess.run([sys.executable, str(PACKAGE / "replay.py"),
                    "--output-dir", str(output)], cwd=tmp_path, check=True,
                   capture_output=True, text=True)
    summary = replay.load(output / "summary.json")
    for group, expected in (("t4", 0.2874950650849502),
                            ("ncsa", 0.29004906236986394),
                            ("adversarial", 0.46536902862933993)):
        assert summary["group_mean_fraction"][group] == pytest.approx(expected, abs=1e-12)
    assert summary["adversarial_minus_ncsa_percentage_points"] == pytest.approx(
        17.5319966259476, abs=1e-10)
